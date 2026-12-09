"""Copy-on-write, no-launch editing for plain-text AEDT projects.

The public service accepts a closed, hash-bound edit manifest.  It never opens
AEDT, imports PyAEDT, mutates the source project, or overwrites an output.
"""

from .model import EditManifest, ManifestError
from .recipes import (
    RecipeRegistryError,
    apply_recipe,
    apply_recipe_file,
    describe_recipe,
    list_recipes,
    plan_recipe,
    plan_recipe_file,
    recipe_catalog,
    recipe_ids,
)
from .service import apply_manifest, plan_manifest
from .transaction import AedtEditRefusal

__all__ = [
    "AedtEditRefusal",
    "EditManifest",
    "ManifestError",
    "RecipeRegistryError",
    "apply_manifest",
    "apply_recipe",
    "apply_recipe_file",
    "describe_recipe",
    "list_recipes",
    "plan_manifest",
    "plan_recipe",
    "plan_recipe_file",
    "recipe_catalog",
    "recipe_ids",
]
