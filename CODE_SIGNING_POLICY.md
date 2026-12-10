# MetaClaw Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## Scope

This policy covers official Windows binaries released for the **MetaClaw** open-source project (`https://github.com/baichengchen/MetaClaw`, published under the **Apache License 2.0**), specifically:

- `MetaClaw-Setup-Online.exe` (Windows Online Installer)
- `metaclaw.exe` (Windows Suite Launcher)

## Team & Roles

All team members enforce multi-factor authentication (MFA) on both GitHub and SignPath:

| Role | Team Members |
| --- | --- |
| **Maintainers / Authors** | Xinyu Zhang (Founder & CEO), Baicheng Chen (Founder & CTO), Xin Na (Founder & Researcher), Xingyu Chen (Founder & Researcher) |
| **Code Reviewers** | Baicheng Chen, Xinyu Zhang |
| **Release Approvers** | Baicheng Chen, Xinyu Zhang |

## Build & Signing Process

1. All releases are built exclusively from reviewed commits on the protected `main` branch of `https://github.com/baichengchen/MetaClaw`, triggered by protected `v*` release tags.
2. Unsigned Windows binaries are built on GitHub-hosted Windows runners via `.github/workflows/sign-windows-installer.yml`.
3. Signing requests are submitted to SignPath through the protected `release-signing` GitHub Environment (requiring independent human approval; self-approval disabled).
4. Returned executables are verified with Windows SDK `signtool verify /pa /all /tw` (`scripts/verify-trusted-signature.mjs`) requiring a valid public chain to **SignPath Foundation** and a verified RFC 3161 timestamp before publication.

## Privacy Policy

MetaClaw local simulation runtimes and installers do not transfer user simulation models, geometries, or personal data to external servers. The full MetaHz privacy policy is published at <https://metahz.ai/privacy>.

## Contact

Security, licensing, or signing inquiries: <cs@metahz.ai>.
