"""Deployment safety/contracts without installs, network, or CUDA execution."""
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest

DEPLOY_ROOT = Path(__file__).resolve().parents[1] / "deploy"
sys.path.insert(0,str(DEPLOY_ROOT))
import deploy
import bootstrap_python


@pytest.mark.parametrize("system",["windows","linux"])
def test_wheel_locks_bind_complete_inventory_to_exact_artifacts(system):
    lock, inventory = deploy.lock_paths(system)
    packages = deploy.protocol.read(inventory)
    lines = [x for x in lock.read_text().splitlines() if x and not x.startswith("#")]
    assert len(lines) == len(packages) == len({x["name"] for x in packages})
    assert len(packages) >= 80
    for line,package in zip(lines,packages):
        assert line == f"{package['name']} @ {package['url']} --hash=sha256:{package['sha256']}"
        assert len(package["sha256"]) == 64
        assert package["url"].startswith(("https://files.pythonhosted.org/", "https://download.pytorch.org/"))
        assert package["url"].endswith(".whl")
    versions = {p["name"]:p["version"] for p in packages}
    assert versions["torch"] == "2.13.0+cu130"
    assert versions["torchvision"] == "0.28.0+cu130"
    assert "xformers" not in versions
    assert ("triton" in versions) == (system == "linux")


@pytest.mark.parametrize("bad",[deploy.REPO_ROOT,deploy.REPO_ROOT / "tmp" / "runtime",Path.home(),Path(Path.home().anchor)])
def test_runtime_must_be_dedicated_and_external(bad):
    with pytest.raises(deploy.DeploymentError,match="dedicated"):
        deploy.checked_runtime(bad)


def test_foreign_runtime_is_rejected_without_mutation(tmp_path,monkeypatch):
    monkeypatch.setattr(deploy,"REPO_ROOT",tmp_path / "fictional-source-root")
    root = tmp_path / "existing"
    root.mkdir()
    sentinel = root / "user-file.txt"
    sentinel.write_text("preserve")
    monkeypatch.setattr(deploy,"python_identity",lambda _: {"executable":"python311","version":"3.11.15"})
    monkeypatch.setattr(deploy,"nvidia_inventory",lambda: [{"name":"GPU"}])
    args = deploy.parser().parse_args(["install","--runtime-dir",str(root)])
    with pytest.raises(deploy.DeploymentError,match="never adopted"):
        deploy.install(args)
    assert list(root.iterdir()) == [sentinel]
    assert sentinel.read_text() == "preserve"


def test_install_dry_run_has_no_writes_and_no_install_subprocess(tmp_path,monkeypatch):
    monkeypatch.setattr(deploy,"REPO_ROOT",tmp_path / "fictional-source-root")
    root = tmp_path / "planned"
    monkeypatch.setattr(deploy,"python_identity",lambda _: {"executable":"python311","version":"3.11.15"})
    monkeypatch.setattr(deploy,"nvidia_inventory",lambda: [{"name":"GPU"}])
    monkeypatch.setattr(deploy,"run",lambda *a,**kw: pytest.fail("dry-run must not install"))
    args = deploy.parser().parse_args(["install","--runtime-dir",str(root),"--dry-run"])
    result = deploy.install(args)
    assert result["state"] == "plan_only"
    assert not root.exists()
    assert "--require-hashes" in result["commands"][-1]
    assert "--no-deps" in result["commands"][-1]
    assert result["commands"][2][1:4] == ["-I","-m","venv"]


def test_wrong_commit_does_not_checkout_or_modify(tmp_path,monkeypatch):
    (tmp_path / ".git").mkdir()
    calls = []
    def runner(argv,**kwargs):
        calls.append(argv)
        return "f"*40
    monkeypatch.setattr(deploy,"run",runner)
    with pytest.raises(deploy.DeploymentError,match="commit mismatch"):
        deploy.validate_checkout(tmp_path)
    assert len(calls) == 1
    assert calls[0][-2:] == ["rev-parse","HEAD"]


def test_modified_checkout_fails_closed(tmp_path,monkeypatch):
    (tmp_path / ".git").mkdir()
    responses = iter([deploy.COMFY_COMMIT," M main.py"])
    monkeypatch.setattr(deploy,"run",lambda *a,**k:next(responses))
    with pytest.raises(deploy.DeploymentError,match="local modifications"):
        deploy.validate_checkout(tmp_path)


def test_untracked_python_source_fails_closed(tmp_path,monkeypatch):
    (tmp_path / ".git").mkdir()
    responses = iter([deploy.COMFY_COMMIT,"","shadow.py"])
    monkeypatch.setattr(deploy,"run",lambda *a,**k:next(responses))
    with pytest.raises(deploy.DeploymentError,match="untracked executable"):
        deploy.validate_checkout(tmp_path)


def test_environment_drift_rejected_before_launch(monkeypatch):
    monkeypatch.setattr(deploy,"run",lambda *a,**k:deploy.protocol.yaml.dumps({"packages":{"torch":"0.0"},"differences":{"torch":{"actual":"0.0","expected":"2.13.0+cu130"}}}))
    with pytest.raises(deploy.DeploymentError,match="differs from the exact"):
        deploy.verify_packages(Path("python"))


def test_subprocess_failure_propagates(monkeypatch):
    monkeypatch.setattr(deploy.subprocess,"run",lambda *a,**k:subprocess.CompletedProcess(a[0],17,stdout="",stderr="boom"))
    with pytest.raises(deploy.DeploymentError,match=r"failed \(17\)"):
        deploy.run(["git","clone"])


def test_model_hash_is_verified_not_just_size(tmp_path,monkeypatch):
    model_dir = tmp_path / "source" / "models"
    model_dir.mkdir(parents=True)
    comfy = tmp_path / "ComfyUI"
    file = comfy / "models" / "vae" / "weights.safetensors"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"good")
    entry = {"path":"split_files/vae/weights.safetensors","comfy_folder":"vae","bytes":4,"sha256":deploy.sha256(file)}
    zoo = {"models":[{"id":"test","repo":"maker/model","revision_sha":"a"*40,"files":[entry]}]}
    deploy.protocol.write_new(model_dir / "zoo.yaml", zoo)
    monkeypatch.setattr(deploy,"VIDEO_ROOT",tmp_path / "source")
    result = deploy.verify_models(comfy,"test")
    assert result["files"][0]["sha256"] == entry["sha256"]
    file.write_bytes(b"evil")
    with pytest.raises(deploy.DeploymentError,match="SHA256 mismatch"):
        deploy.verify_models(comfy,"test")


def test_launch_is_loopback_without_custom_nodes(tmp_path):
    argv = deploy.launch_command(tmp_path,8188)
    assert argv[argv.index("--listen")+1] == "127.0.0.1"
    assert "--disable-all-custom-nodes" in argv
    assert "--disable-api-nodes" in argv
    assert "--use-pytorch-cross-attention" in argv
    with pytest.raises(deploy.DeploymentError):
        deploy.launch_command(tmp_path,22)


def test_selected_gpu_used_in_same_child_environment(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","99")
    monkeypatch.setenv("PYTHONPATH","unsafe-extension")
    env = deploy.gpu_environment(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert "PYTHONPATH" not in env


def test_bootstrap_archive_only_reads_expected_binary():
    data = io.BytesIO()
    with zipfile.ZipFile(data,"w") as z:
        z.writestr("../../unwanted","danger")
        z.writestr("uv.exe",b"expected")
    assert bootstrap_python.extract_uv(data.getvalue(),"windows") == b"expected"
    data = io.BytesIO()
    with tarfile.open(fileobj=data,mode="w:gz") as t:
        info = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
        info.size = 8
        t.addfile(info,io.BytesIO(b"expected"))
    assert bootstrap_python.extract_uv(data.getvalue(),"linux") == b"expected"


def test_bootstrap_symlink_is_rejected():
    data = io.BytesIO()
    with tarfile.open(fileobj=data,mode="w:gz") as t:
        info = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        t.addfile(info)
    with pytest.raises(deploy.DeploymentError,match="regular file"):
        bootstrap_python.extract_uv(data.getvalue(),"linux")


def test_bootstrap_dry_run_never_fetches_or_creates(tmp_path,monkeypatch):
    monkeypatch.setattr(deploy,"REPO_ROOT",tmp_path / "fictional-source-root")
    monkeypatch.setattr(bootstrap_python.urllib.request,"urlopen",lambda *a,**k:pytest.fail("network in dry-run"))
    root = tmp_path / "bootstrap"
    result = bootstrap_python.bootstrap(root,dry_run=True)
    assert result["state"] == "plan_only"
    assert not root.exists()
