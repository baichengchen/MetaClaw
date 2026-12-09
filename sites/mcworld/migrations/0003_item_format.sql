-- MCW-006: stored format and original file name of each MCItem (docs/architecture/mcworld.md section 5).
-- format: json (JSON text through the JSON route), toml (TOML design file), binary (AEDT or a foreign file).
ALTER TABLE items ADD COLUMN format TEXT NOT NULL DEFAULT 'json';
-- file_name: original basename of a file upload, NULL for JSON-text items.
ALTER TABLE items ADD COLUMN file_name TEXT;
UPDATE items SET format = 'binary' WHERE kind = 'aedt-project';
