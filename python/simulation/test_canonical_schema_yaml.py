"""Schema serialization only; no profile extraction or native construction."""
from jsonschema import Draft202012Validator
from simulation import canonical_validator
from simulation.simir import skill_converter


def test_legacy_profile_and_extraction_schemas_still_reject_missing_required_fields():
    validator=canonical_validator._schema_validator()
    assert list(validator.iter_errors({}))
    schema=skill_converter.load_canonical_extraction_schema()
    Draft202012Validator.check_schema(schema)
    assert list(Draft202012Validator(schema).iter_errors({}))
    assert canonical_validator.SCHEMA_PATH.suffix=='.yaml'
    assert skill_converter.EXTRACTION_SCHEMA_PATH.suffix=='.yaml'
