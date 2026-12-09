-- MCW community interface: public creator id, official flag, featured flag, Studio opens.
-- Nullable or defaulted columns only, so the previous Worker keeps working on the migrated database.
ALTER TABLE users ADD COLUMN public_id TEXT;
ALTER TABLE users ADD COLUMN official INTEGER NOT NULL DEFAULT 0;
UPDATE users SET public_id = lower(hex(randomblob(5))) WHERE public_id IS NULL;
CREATE UNIQUE INDEX users_public_id ON users(public_id);
ALTER TABLE items ADD COLUMN featured_at INTEGER;
ALTER TABLE items ADD COLUMN opens INTEGER NOT NULL DEFAULT 0;
CREATE INDEX items_featured ON items(status, featured_at DESC, id DESC);
CREATE INDEX download_events_item_time ON download_events(item_id, created_at);
