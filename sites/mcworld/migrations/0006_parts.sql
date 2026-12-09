-- MCWorld parts library (lane mcwparts DESIGN-PARTS.md section 1). Additive only; needs 0004.
-- items.library = 1 marks an item that is a part (a row in parts), so listings exclude or cap parts by index.
ALTER TABLE items ADD COLUMN library INTEGER NOT NULL DEFAULT 0;
CREATE INDEX items_lib_new ON items(status, library, created_at DESC, id DESC);
CREATE INDEX items_lib_popular ON items(status, library, downloads DESC, created_at DESC, id DESC);
CREATE INDEX items_lib_featured ON items(status, library, featured_at DESC, id DESC);

-- One row per family: the official collection of that family.
CREATE TABLE part_families (
  family TEXT PRIMARY KEY,                 -- signal-via, microstrip-bend, microstrip-step, microstrip-tee, microstrip-to-stripline, bga-ball-transition
  source_key TEXT NOT NULL UNIQUE,         -- via, bend, step, tee, ms2sl, bga
  id_code TEXT NOT NULL UNIQUE,            -- v, b, s, t, m, g (second character of the item id)
  position INTEGER NOT NULL,
  label TEXT NOT NULL, plural TEXT NOT NULL, description TEXT NOT NULL,
  ports INTEGER NOT NULL,
  f_start_hz REAL NOT NULL, f_stop_hz REAL NOT NULL, f_points INTEGER NOT NULL,
  params TEXT NOT NULL,                    -- JSON array of ParamSpec in slot order (section 1.6)
  categories TEXT NOT NULL DEFAULT '[]',   -- JSON array of category names in display order
  part_count INTEGER NOT NULL DEFAULT 0,   -- published parts, recomputed by the finishing batch
  cover_item_id TEXT,
  archive_key TEXT, archive_bytes INTEGER, archive_parts INTEGER, archive_built_at INTEGER,
  archive_downloads INTEGER NOT NULL DEFAULT 0,
  source_version TEXT NOT NULL, updated_at INTEGER NOT NULL);

-- One row per part item.
CREATE TABLE parts (
  item_id TEXT PRIMARY KEY, family TEXT NOT NULL, sample INTEGER NOT NULL,
  category TEXT NOT NULL DEFAULT '', ports INTEGER NOT NULL,
  p1 REAL, p2 REAL, p3 REAL, p4 REAL, p5 REAL, p6 REAL, p7 REAL, p8 REAL, p9 REAL, p10 REAL,
  c1 TEXT,                                 -- the family's one text choice (via_span, gnd_pattern), else NULL
  rl_min_db REAL NOT NULL,                 -- worst return loss over the band: min over f of -20 log10 |S11|
  il_max_db REAL NOT NULL,                 -- worst insertion loss over the band: max over f of -20 log10 |S21|
  facts TEXT NOT NULL,                     -- JSON facts block metahz.part-facts/1 (section 1.6)
  source_version TEXT NOT NULL,
  UNIQUE (family, sample));
CREATE INDEX parts_p1 ON parts(family, p1, item_id);
CREATE INDEX parts_p2 ON parts(family, p2, item_id);
CREATE INDEX parts_p3 ON parts(family, p3, item_id);
CREATE INDEX parts_p4 ON parts(family, p4, item_id);
CREATE INDEX parts_p5 ON parts(family, p5, item_id);
CREATE INDEX parts_p6 ON parts(family, p6, item_id);
CREATE INDEX parts_p7 ON parts(family, p7, item_id);
CREATE INDEX parts_p8 ON parts(family, p8, item_id);
CREATE INDEX parts_p9 ON parts(family, p9, item_id);
CREATE INDEX parts_p10 ON parts(family, p10, item_id);
CREATE INDEX parts_c1 ON parts(family, c1, item_id);
CREATE INDEX parts_category ON parts(family, category, item_id);
CREATE INDEX parts_rl ON parts(family, rl_min_db, item_id);
CREATE INDEX parts_il ON parts(family, il_max_db, item_id);

-- Attachments and the curve image of a part (the Touchstone and the cover stay on the item).
CREATE TABLE part_files (
  item_id TEXT NOT NULL, slot TEXT NOT NULL,   -- parameters | geometry | plot
  file_name TEXT NOT NULL, content_type TEXT NOT NULL, bytes INTEGER NOT NULL,
  PRIMARY KEY (item_id, slot));

CREATE TABLE part_neighbours (
  item_id TEXT NOT NULL, rank INTEGER NOT NULL, neighbour_id TEXT NOT NULL, distance REAL NOT NULL,
  PRIMARY KEY (item_id, rank));

-- One row per account, family and UTC day an archive was downloaded.
CREATE TABLE part_archive_events (
  uid TEXT NOT NULL, family TEXT NOT NULL, day TEXT NOT NULL, created_at INTEGER NOT NULL,
  PRIMARY KEY (uid, family, day));
CREATE INDEX part_archive_events_family ON part_archive_events(family);

-- Import ledger: one row per applied SQL batch (resume and verification).
CREATE TABLE part_imports (
  batch TEXT PRIMARY KEY, source_version TEXT NOT NULL, items INTEGER NOT NULL, applied_at INTEGER NOT NULL);
