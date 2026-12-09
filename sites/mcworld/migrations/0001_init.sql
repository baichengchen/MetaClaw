-- MCWorld schema (docs/architecture/mcworld.md section 5).
-- All times are integer milliseconds since the epoch, UTC. day is YYYY-MM-DD UTC.

CREATE TABLE users (
  uid TEXT PRIMARY KEY, display_name TEXT NOT NULL, points INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL);

CREATE TABLE items (
  id TEXT PRIMARY KEY, owner_uid TEXT NOT NULL REFERENCES users(uid),
  kind TEXT NOT NULL, schema TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL,
  tags TEXT NOT NULL,            -- JSON array of strings
  license TEXT NOT NULL, summary TEXT NOT NULL,   -- summary: JSON object of display facts
  payload_bytes INTEGER NOT NULL, has_thumbnail INTEGER NOT NULL DEFAULT 0,
  remix_of TEXT, status TEXT NOT NULL DEFAULT 'published',  -- published | hidden | removed
  downloads INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE INDEX items_listing ON items(status, kind, created_at DESC);
CREATE INDEX items_owner ON items(owner_uid, created_at DESC);
-- The two listing orders without a kind filter, so LIMIT stops the scan (no sort step).
CREATE INDEX items_new ON items(status, created_at DESC, id DESC);
CREATE INDEX items_popular ON items(status, downloads DESC, created_at DESC, id DESC);

CREATE TABLE upload_events (       -- one row per accepted upload; never deleted
  uid TEXT NOT NULL, day TEXT NOT NULL, item_id TEXT NOT NULL, created_at INTEGER NOT NULL,
  PRIMARY KEY (uid, item_id));
CREATE INDEX upload_events_day ON upload_events(uid, day);

CREATE TABLE download_events (     -- one row per account, item and day
  uid TEXT NOT NULL, item_id TEXT NOT NULL, day TEXT NOT NULL, created_at INTEGER NOT NULL,
  PRIMARY KEY (uid, item_id, day));
CREATE INDEX download_events_day ON download_events(uid, day);
-- Addition to the contract: items.downloads is recomputed as the count of an item's
-- download events, so the count needs an index by item.
CREATE INDEX download_events_item ON download_events(item_id);

CREATE TABLE points_ledger (
  id INTEGER PRIMARY KEY AUTOINCREMENT, uid TEXT NOT NULL, delta INTEGER NOT NULL,
  reason TEXT NOT NULL,            -- download | upload | admin_removal
  item_id TEXT, created_at INTEGER NOT NULL);
CREATE UNIQUE INDEX points_once ON points_ledger(uid, reason, item_id);

CREATE TABLE tickets (
  token TEXT PRIMARY KEY, uid TEXT NOT NULL, item_id TEXT NOT NULL,
  expires_at INTEGER NOT NULL, used_at INTEGER);  -- used_at stays NULL: redemption deletes the row
CREATE INDEX tickets_expiry ON tickets(expires_at);       -- expired tickets are deleted on each new ticket
CREATE INDEX tickets_uid ON tickets(uid, expires_at);     -- live tickets per account (at most 10)

CREATE TABLE reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL, uid TEXT NOT NULL,
  reason TEXT NOT NULL, created_at INTEGER NOT NULL, UNIQUE (item_id, uid));
