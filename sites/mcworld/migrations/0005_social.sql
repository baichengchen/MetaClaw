-- MCWorld social layer (docs/architecture/mcworld.md section 13). Additive only; needs 0004.
-- Counters are recomputed from their relation tables in the same batch as every relation write.

ALTER TABLE users ADD COLUMN follower_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN following_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN likes_public INTEGER NOT NULL DEFAULT 1;   -- 1: the Likes tab is public
ALTER TABLE items ADD COLUMN like_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE items ADD COLUMN save_count INTEGER NOT NULL DEFAULT 0;     -- accounts that saved it (any collection)
ALTER TABLE items ADD COLUMN comment_count INTEGER NOT NULL DEFAULT 0;  -- visible comments and replies
ALTER TABLE items ADD COLUMN make_count INTEGER NOT NULL DEFAULT 0;     -- visible makes
-- Remix children of an item (the remix count is a correlated COUNT on this index, never stored).
CREATE INDEX items_remix ON items(remix_of, status, created_at DESC, id DESC);
-- Trending reads the last 14 days of downloads by time.
CREATE INDEX download_events_recent ON download_events(created_at);

CREATE TABLE likes (
  uid TEXT NOT NULL, item_id TEXT NOT NULL, created_at INTEGER NOT NULL,
  PRIMARY KEY (uid, item_id));
CREATE INDEX likes_item ON likes(item_id);
CREATE INDEX likes_uid ON likes(uid, created_at DESC, item_id DESC);   -- Likes tab, daily quota
CREATE INDEX likes_recent ON likes(created_at);                         -- trending

CREATE TABLE collections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, owner_uid TEXT NOT NULL, name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  is_public INTEGER NOT NULL DEFAULT 0,       -- private by default
  is_default INTEGER NOT NULL DEFAULT 0,      -- the account's "Saved" collection
  locked_private INTEGER NOT NULL DEFAULT 0,  -- an administrator hid it: stays private
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE INDEX collections_owner ON collections(owner_uid, updated_at DESC, id DESC);
CREATE UNIQUE INDEX collections_one_default ON collections(owner_uid) WHERE is_default = 1;

CREATE TABLE collection_items (
  collection_id INTEGER NOT NULL, item_id TEXT NOT NULL,
  owner_uid TEXT NOT NULL,                    -- the collection's owner, copied for counting saves
  added_at INTEGER NOT NULL,
  PRIMARY KEY (collection_id, item_id));
CREATE INDEX collection_items_list ON collection_items(collection_id, added_at DESC, item_id DESC);
CREATE INDEX collection_items_item ON collection_items(item_id, owner_uid);   -- save_count, viewer state
CREATE INDEX collection_items_owner ON collection_items(owner_uid, added_at); -- daily quota
CREATE INDEX collection_items_recent ON collection_items(added_at);           -- trending

CREATE TABLE comments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL, author_uid TEXT NOT NULL,
  parent_id INTEGER,                          -- NULL: top level; else a top-level comment of the same item
  body TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'visible',     -- visible | deleted | hidden | removed
  created_at INTEGER NOT NULL, deleted_at INTEGER,
  deleted_by TEXT);                           -- author | item_owner | admin | account
CREATE INDEX comments_thread ON comments(item_id, parent_id, id);
CREATE INDEX comments_replies ON comments(parent_id, id);
CREATE INDEX comments_author ON comments(author_uid, created_at);

CREATE TABLE makes (
  id TEXT PRIMARY KEY,                        -- 10 Crockford characters (newItemId)
  item_id TEXT NOT NULL, author_uid TEXT NOT NULL,
  method TEXT NOT NULL,                       -- simulation | fabrication | measurement
  agreement TEXT,                             -- matches | partial | differs | NULL
  tool TEXT NOT NULL DEFAULT '', note TEXT NOT NULL,
  results TEXT NOT NULL DEFAULT '[]',         -- JSON array of MakeResult, at most 8
  image_type TEXT,                            -- png | jpeg | webp | NULL
  image_bytes INTEGER NOT NULL DEFAULT 0, image_width INTEGER, image_height INTEGER,
  status TEXT NOT NULL DEFAULT 'visible',     -- visible | deleted | hidden | removed
  created_at INTEGER NOT NULL, deleted_at INTEGER);
CREATE INDEX makes_item ON makes(item_id, status, created_at DESC, id DESC);
CREATE INDEX makes_author ON makes(author_uid, created_at DESC, id DESC);   -- Makes tab, daily quota
CREATE INDEX makes_recent ON makes(created_at);                              -- trending

CREATE TABLE follows (
  follower_uid TEXT NOT NULL, followee_uid TEXT NOT NULL, created_at INTEGER NOT NULL,
  PRIMARY KEY (follower_uid, followee_uid));
CREATE INDEX follows_followee ON follows(followee_uid, created_at DESC, follower_uid);
CREATE INDEX follows_follower ON follows(follower_uid, created_at DESC, followee_uid);

CREATE TABLE notifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recipient_uid TEXT NOT NULL,
  kind TEXT NOT NULL,                         -- comment | reply | make | remix | follow
  actor_uid TEXT NOT NULL, item_id TEXT,
  ref TEXT NOT NULL DEFAULT '',               -- comment id, make id, child item id, '' for follow
  created_at INTEGER NOT NULL, read_at INTEGER,
  UNIQUE (recipient_uid, kind, actor_uid, ref));
CREATE INDEX notifications_recipient ON notifications(recipient_uid, id DESC);
CREATE INDEX notifications_unread ON notifications(recipient_uid, read_at);

CREATE TABLE content_reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_type TEXT NOT NULL,                  -- comment | make | collection
  target_id TEXT NOT NULL, item_id TEXT, uid TEXT NOT NULL, reason TEXT NOT NULL,
  created_at INTEGER NOT NULL, resolved_at INTEGER,
  resolution TEXT,                            -- resolved | dismissed | hidden | removed
  resolved_by TEXT,
  UNIQUE (target_type, target_id, uid));
CREATE INDEX content_reports_open ON content_reports(resolved_at, id);
CREATE INDEX content_reports_uid ON content_reports(uid);

CREATE TABLE trending (
  item_id TEXT PRIMARY KEY, score REAL NOT NULL, computed_at INTEGER NOT NULL);
CREATE INDEX trending_rank ON trending(score DESC, item_id DESC);

CREATE TABLE social_meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
INSERT INTO social_meta (key, value) VALUES ('trending_computed_at', 0);
