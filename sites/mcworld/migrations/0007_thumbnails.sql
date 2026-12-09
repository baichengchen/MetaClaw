-- Thumbnail guarantee (lane mcwthumb). Nullable or defaulted columns only: the previous Worker keeps working.
ALTER TABLE items ADD COLUMN thumbnail_type TEXT;            -- 'png' | 'webp' | 'svg'; NULL + has_thumbnail=1 = png (pre-0007)
ALTER TABLE items ADD COLUMN thumbnail_source TEXT;          -- 'client' | 'generated'
ALTER TABLE items ADD COLUMN thumbnail_generator INTEGER;    -- GENERATOR_VERSION for generated images, else NULL
ALTER TABLE items ADD COLUMN thumbnail_rev INTEGER NOT NULL DEFAULT 0;   -- bumps on every change; ?v= in the URL
ALTER TABLE items ADD COLUMN cover_type TEXT;                -- 'png' | 'webp' | NULL (no cover)
ALTER TABLE items ADD COLUMN cover_rev INTEGER NOT NULL DEFAULT 0;
ALTER TABLE items ADD COLUMN image_changes INTEGER NOT NULL DEFAULT 0;   -- owner image writes, capped
UPDATE items SET thumbnail_type = 'png', thumbnail_source = 'client', thumbnail_rev = 1
  WHERE has_thumbnail = 1 AND thumbnail_type IS NULL;
CREATE INDEX items_thumbnail_pending ON items(has_thumbnail, id);
