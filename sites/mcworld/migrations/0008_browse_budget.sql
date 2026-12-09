-- Public browse read models. Old workers continue to write the source tables.
-- Packed search data is separated by scope and the last Crockford id character.
CREATE TABLE browse_control (
  id INTEGER PRIMARY KEY CHECK(id = 1), enabled INTEGER NOT NULL CHECK(enabled IN (0, 1))
);
-- The previous Worker uses D1 meta.changes for admission. Trigger changes
-- are included in that metadata. Enable maintenance after Worker rollout.
INSERT INTO browse_control VALUES (1, 0);

CREATE TABLE browse_catalog (
  library INTEGER NOT NULL, shard TEXT NOT NULL, entries TEXT NOT NULL,
  PRIMARY KEY (library, shard)
) WITHOUT ROWID;
CREATE VIEW browse_catalog_source AS
  SELECT i.id, i.library, substr(i.id, -1) AS shard,
         json_array(i.owner_uid, i.kind, i.license, json(i.tags), i.featured_at,
                    i.created_at, i.downloads, lower(i.title), lower(i.description), u.official) AS entry
  FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.status = 'published';

CREATE TABLE browse_counts (
  library INTEGER NOT NULL, dimension TEXT NOT NULL, value TEXT NOT NULL, n INTEGER NOT NULL,
  PRIMARY KEY (library, dimension, value)
) WITHOUT ROWID;
-- A global count stream makes the top 40 exact even when a tag is popular in both scopes.
CREATE INDEX browse_counts_rank ON browse_counts(library, n DESC, value) WHERE dimension = 'tag' AND n > 0;
CREATE VIEW browse_count_source AS
  SELECT i.id, i.library, i.kind, i.license, i.tags, i.featured_at, u.official
  FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.status = 'published';
CREATE VIEW browse_count_values AS
  SELECT s.id, s.library, d.key AS dimension, v.value
  FROM browse_count_source s
  CROSS JOIN json_each(json_object(
    'total', json_array(''), 'kind', json_array(s.kind), 'license', json_array(s.license), 'tag', json(s.tags),
    'official', json_array(CASE WHEN s.official = 1 THEN '' END),
    'featured', json_array(CASE WHEN s.featured_at IS NOT NULL THEN '' END)
  )) d CROSS JOIN json_each(d.value) v WHERE v.value IS NOT NULL;
CREATE VIEW browse_count_change AS SELECT 0 AS library, '' AS dimension, '' AS value, 0 AS delta WHERE 0;
CREATE TRIGGER browse_count_change_apply INSTEAD OF INSERT ON browse_count_change BEGIN
  INSERT INTO browse_counts (library, dimension, value, n)
  VALUES (NEW.library, NEW.dimension, NEW.value, NEW.delta), (2, NEW.dimension, NEW.value, NEW.delta)
  ON CONFLICT(library, dimension, value) DO UPDATE SET n = n + excluded.n;
  DELETE FROM browse_counts WHERE library IN (NEW.library, 2)
    AND dimension = NEW.dimension AND value = NEW.value AND n = 0;
END;

CREATE TABLE browse_makers (
  uid TEXT PRIMARY KEY, designs INTEGER NOT NULL, downloads INTEGER NOT NULL, likes INTEGER NOT NULL
) WITHOUT ROWID;
CREATE VIEW browse_maker_change AS SELECT '' AS uid, 0 AS designs, 0 AS downloads, 0 AS likes WHERE 0;
CREATE TRIGGER browse_maker_change_apply INSTEAD OF INSERT ON browse_maker_change BEGIN
  INSERT INTO browse_makers (uid, designs, downloads, likes)
  VALUES (NEW.uid, NEW.designs, NEW.downloads, NEW.likes)
  ON CONFLICT(uid) DO UPDATE SET designs = designs + excluded.designs,
    downloads = downloads + excluded.downloads, likes = likes + excluded.likes;
  DELETE FROM browse_makers WHERE uid = NEW.uid AND designs = 0;
END;

CREATE TABLE browse_remixes (id TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID;
CREATE VIEW browse_remix_change AS SELECT '' AS id, 0 AS delta WHERE 0;
CREATE TRIGGER browse_remix_change_apply INSTEAD OF INSERT ON browse_remix_change WHEN NEW.id IS NOT NULL BEGIN
  INSERT INTO browse_remixes (id, n) VALUES (NEW.id, NEW.delta)
  ON CONFLICT(id) DO UPDATE SET n = n + excluded.n;
  DELETE FROM browse_remixes WHERE id = NEW.id AND n = 0;
END;

CREATE VIEW browse_item_change AS SELECT '' AS id, 0 AS delta WHERE 0;
CREATE TRIGGER browse_item_change_apply INSTEAD OF INSERT ON browse_item_change BEGIN
  INSERT INTO browse_count_change
    SELECT library, dimension, value, NEW.delta FROM browse_count_values WHERE id = NEW.id;
  INSERT INTO browse_maker_change
    SELECT owner_uid, NEW.delta, NEW.delta * downloads, NEW.delta * like_count
    FROM items WHERE id = NEW.id AND status = 'published';
  INSERT INTO browse_remix_change
    SELECT remix_of, NEW.delta FROM items WHERE id = NEW.id AND status = 'published' AND remix_of IS NOT NULL;
END;

CREATE VIEW browse_catalog_write AS SELECT '' AS id WHERE 0;
CREATE TRIGGER browse_catalog_write_apply INSTEAD OF INSERT ON browse_catalog_write BEGIN
  INSERT INTO browse_catalog (library, shard, entries)
    SELECT library, shard, json_object(id, json(entry))
    FROM browse_catalog_source WHERE id = NEW.id
    ON CONFLICT(library, shard) DO UPDATE SET entries = json_patch(entries, excluded.entries);
END;

CREATE TRIGGER browse_item_insert AFTER INSERT ON items WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.status = 'published') BEGIN
  INSERT INTO browse_item_change VALUES (NEW.id, 1);
  INSERT INTO browse_catalog_write VALUES (NEW.id);
END;
CREATE TRIGGER browse_item_delete BEFORE DELETE ON items WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'published') BEGIN
  INSERT INTO browse_item_change VALUES (OLD.id, -1);
  UPDATE browse_catalog SET entries = json_remove(entries, '$."' || OLD.id || '"')
    WHERE library = OLD.library AND shard = substr(OLD.id, -1);
END;
CREATE TRIGGER browse_item_before_update BEFORE UPDATE OF status, library, kind, license, tags, featured_at, owner_uid, remix_of ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'published' AND (NEW.status IS NOT OLD.status OR NEW.library IS NOT OLD.library
  OR NEW.kind IS NOT OLD.kind OR NEW.license IS NOT OLD.license OR NEW.tags IS NOT OLD.tags
  OR (NEW.featured_at IS NULL) <> (OLD.featured_at IS NULL) OR NEW.owner_uid IS NOT OLD.owner_uid
  OR NEW.remix_of IS NOT OLD.remix_of)) BEGIN
  INSERT INTO browse_item_change VALUES (OLD.id, -1);
  UPDATE browse_catalog SET entries = json_remove(entries, '$."' || OLD.id || '"')
    WHERE library = OLD.library AND shard = substr(OLD.id, -1)
      AND (NEW.status <> 'published' OR NEW.library <> OLD.library);
END;
CREATE TRIGGER browse_item_after_update AFTER UPDATE OF status, library, kind, license, tags, featured_at, owner_uid, remix_of ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.status = 'published' AND (NEW.status IS NOT OLD.status OR NEW.library IS NOT OLD.library
  OR NEW.kind IS NOT OLD.kind OR NEW.license IS NOT OLD.license OR NEW.tags IS NOT OLD.tags
  OR (NEW.featured_at IS NULL) <> (OLD.featured_at IS NULL) OR NEW.owner_uid IS NOT OLD.owner_uid
  OR NEW.remix_of IS NOT OLD.remix_of)) BEGIN
  INSERT INTO browse_item_change VALUES (NEW.id, 1);
END;
CREATE TRIGGER browse_item_edit AFTER UPDATE OF status, library, owner_uid, kind, license, tags, featured_at, created_at, downloads, title, description ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.status = 'published' AND (NEW.status IS NOT OLD.status OR NEW.library IS NOT OLD.library
  OR NEW.owner_uid IS NOT OLD.owner_uid OR NEW.kind IS NOT OLD.kind OR NEW.license IS NOT OLD.license
  OR NEW.tags IS NOT OLD.tags OR NEW.featured_at IS NOT OLD.featured_at OR NEW.created_at IS NOT OLD.created_at
  OR NEW.downloads IS NOT OLD.downloads OR NEW.title IS NOT OLD.title OR NEW.description IS NOT OLD.description)) BEGIN
  INSERT INTO browse_catalog_write VALUES (NEW.id);
END;
CREATE TRIGGER browse_item_engagement AFTER UPDATE OF downloads, like_count ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'published' AND NEW.status = 'published' AND NEW.owner_uid = OLD.owner_uid
  AND NEW.library = OLD.library AND NEW.kind = OLD.kind AND NEW.license = OLD.license AND NEW.tags = OLD.tags
  AND (NEW.featured_at IS NULL) = (OLD.featured_at IS NULL) AND NEW.remix_of IS OLD.remix_of
  AND (NEW.downloads <> OLD.downloads OR NEW.like_count <> OLD.like_count)) BEGIN
  INSERT INTO browse_maker_change VALUES (NEW.owner_uid, 0, NEW.downloads - OLD.downloads, NEW.like_count - OLD.like_count);
END;
CREATE TRIGGER browse_owner_official AFTER UPDATE OF official ON users WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.official <> OLD.official) BEGIN
  INSERT INTO browse_count_change
    SELECT library, 'official', '', (NEW.official - OLD.official) * COUNT(*)
    FROM items WHERE owner_uid = NEW.uid AND status = 'published' GROUP BY library;
  INSERT INTO browse_catalog (library, shard, entries)
    SELECT library, shard, json_group_object(id, json(entry)) FROM browse_catalog_source
    WHERE id IN (SELECT id FROM items WHERE owner_uid = NEW.uid) GROUP BY library, shard
    ON CONFLICT(library, shard) DO UPDATE SET entries = json_patch(entries, excluded.entries);
END;

CREATE TABLE browse_follows (uid TEXT PRIMARY KEY, following TEXT NOT NULL) WITHOUT ROWID;
CREATE TRIGGER browse_follow_insert AFTER INSERT ON follows
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  INSERT INTO browse_follows VALUES (NEW.follower_uid, json_object(NEW.followee_uid, 1))
  ON CONFLICT(uid) DO UPDATE SET following = json_patch(following, excluded.following);
END;
CREATE TRIGGER browse_follow_delete AFTER DELETE ON follows
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  UPDATE browse_follows SET following = json_patch(following, json_object(OLD.followee_uid, NULL))
  WHERE uid = OLD.follower_uid;
END;

-- Legacy item trending: UTC-day partitions hold timestamps, so the rolling 7-day
-- boundary retains millisecond precision without a GET scanning download events.
CREATE TABLE browse_download_days (day TEXT PRIMARY KEY, events TEXT NOT NULL) WITHOUT ROWID;
CREATE TRIGGER browse_download_insert AFTER INSERT ON download_events
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  INSERT INTO browse_download_days VALUES (NEW.day, json_object(NEW.item_id, json_array(NEW.created_at)))
  ON CONFLICT(day) DO UPDATE SET events = json_set(events, '$."' || NEW.item_id || '"',
    json_insert(COALESCE(json_extract(events, '$."' || NEW.item_id || '"'), '[]'), '$[#]', NEW.created_at));
END;

CREATE TABLE browse_makes (
  item_id TEXT NOT NULL, agreement TEXT NOT NULL, n INTEGER NOT NULL,
  PRIMARY KEY(item_id, agreement)
) WITHOUT ROWID;
CREATE VIEW browse_make_change AS SELECT '' AS item_id, '' AS agreement, 0 AS delta WHERE 0;
CREATE TRIGGER browse_make_change_apply INSTEAD OF INSERT ON browse_make_change BEGIN
  INSERT INTO browse_makes VALUES (NEW.item_id, COALESCE(NEW.agreement, ''), NEW.delta)
  ON CONFLICT(item_id, agreement) DO UPDATE SET n = n + excluded.n;
  DELETE FROM browse_makes WHERE item_id = NEW.item_id AND agreement = COALESCE(NEW.agreement, '') AND n = 0;
END;
CREATE TRIGGER browse_make_insert AFTER INSERT ON makes WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.status = 'visible') BEGIN
  INSERT INTO browse_make_change VALUES (NEW.item_id, NEW.agreement, 1);
END;
CREATE TRIGGER browse_make_update AFTER UPDATE OF status, agreement, item_id ON makes
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status IS NOT NEW.status OR OLD.agreement IS NOT NEW.agreement OR OLD.item_id IS NOT NEW.item_id) BEGIN
  INSERT INTO browse_make_change SELECT OLD.item_id, OLD.agreement, -1 WHERE OLD.status = 'visible';
  INSERT INTO browse_make_change SELECT NEW.item_id, NEW.agreement, 1 WHERE NEW.status = 'visible';
END;
CREATE TRIGGER browse_make_delete AFTER DELETE ON makes WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'visible') BEGIN
  INSERT INTO browse_make_change VALUES (OLD.item_id, OLD.agreement, -1);
END;

CREATE TABLE browse_trending (key INTEGER PRIMARY KEY CHECK(key = 1), computed_at INTEGER NOT NULL, ranks TEXT NOT NULL);
INSERT INTO browse_trending (key, computed_at, ranks)
WITH ranked AS (
  SELECT t.item_id, t.score, i.kind,
    ROW_NUMBER() OVER (PARTITION BY i.kind ORDER BY t.score DESC, t.item_id DESC) AS position
  FROM trending t JOIN items i ON i.id = t.item_id WHERE i.status = 'published'
)
SELECT 1, m.value, (SELECT json_group_array(json_array(item_id, kind, score)) FROM ranked WHERE position <= 96)
FROM social_meta m WHERE m.key = 'trending_computed_at' AND m.value > 0;

CREATE TABLE browse_collections (id INTEGER PRIMARY KEY, entries TEXT NOT NULL);
CREATE VIEW browse_collection_source AS
  SELECT c.collection_id, c.item_id, c.added_at FROM collection_items c
  JOIN items i ON i.id = c.item_id AND i.status = 'published';
CREATE TRIGGER browse_collection_insert AFTER INSERT ON collection_items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  INSERT INTO browse_collections (id, entries)
    SELECT collection_id, json_object(item_id, added_at) FROM browse_collection_source
    WHERE collection_id = NEW.collection_id AND item_id = NEW.item_id
    ON CONFLICT(id) DO UPDATE SET entries = json_patch(entries, excluded.entries);
END;
CREATE TRIGGER browse_collection_entry_delete AFTER DELETE ON collection_items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  UPDATE browse_collections SET entries = json_patch(entries, json_object(OLD.item_id, NULL)) WHERE id = OLD.collection_id;
END;
CREATE TRIGGER browse_collection_delete AFTER DELETE ON collections
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 BEGIN
  DELETE FROM browse_collections WHERE id = OLD.id;
END;
CREATE TRIGGER browse_collection_visibility AFTER UPDATE OF status ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND ((OLD.status = 'published') <> (NEW.status = 'published')) BEGIN
  UPDATE browse_collections SET entries = json_patch(entries, json_object(NEW.id, NULL))
    WHERE NEW.status <> 'published' AND id IN (SELECT collection_id FROM collection_items WHERE item_id = NEW.id);
  INSERT INTO browse_collections (id, entries)
    SELECT collection_id, json_object(item_id, added_at) FROM browse_collection_source
    WHERE NEW.status = 'published' AND item_id = NEW.id
    ON CONFLICT(id) DO UPDATE SET entries = json_patch(entries, excluded.entries);
END;
CREATE TRIGGER browse_collection_item_delete AFTER DELETE ON items WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'published') BEGIN
  UPDATE browse_collections SET entries = json_patch(entries, json_object(OLD.id, NULL))
    WHERE id IN (SELECT collection_id FROM collection_items WHERE item_id = OLD.id);
END;

CREATE TABLE browse_replies (id INTEGER PRIMARY KEY, n INTEGER NOT NULL);
CREATE TABLE browse_comment_roots (item_id TEXT NOT NULL, id INTEGER NOT NULL, PRIMARY KEY(item_id, id)) WITHOUT ROWID;
CREATE INDEX comments_visible_replies ON comments(parent_id, id) WHERE status = 'visible' AND parent_id IS NOT NULL;
CREATE TRIGGER browse_root_insert AFTER INSERT ON comments WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.parent_id IS NULL AND NEW.status = 'visible') BEGIN
  INSERT INTO browse_comment_roots VALUES (NEW.item_id, NEW.id) ON CONFLICT DO NOTHING;
END;
CREATE TRIGGER browse_root_delete AFTER DELETE ON comments WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.parent_id IS NULL) BEGIN
  DELETE FROM browse_comment_roots WHERE item_id = OLD.item_id AND id = OLD.id;
END;
CREATE TRIGGER browse_root_update AFTER UPDATE OF status ON comments WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.parent_id IS NULL AND NEW.status IS NOT OLD.status) BEGIN
  DELETE FROM browse_comment_roots WHERE item_id = NEW.item_id AND id = NEW.id AND NEW.status <> 'visible'
    AND NOT EXISTS (SELECT 1 FROM browse_replies WHERE id = NEW.id);
  INSERT INTO browse_comment_roots SELECT NEW.item_id, NEW.id WHERE NEW.status = 'visible' ON CONFLICT DO NOTHING;
END;
CREATE TRIGGER browse_root_show AFTER INSERT ON browse_replies BEGIN
  INSERT INTO browse_comment_roots SELECT item_id, id FROM comments WHERE id = NEW.id AND parent_id IS NULL ON CONFLICT DO NOTHING;
END;
CREATE TRIGGER browse_root_hide AFTER DELETE ON browse_replies BEGIN
  DELETE FROM browse_comment_roots WHERE (item_id, id) IN
    (SELECT item_id, id FROM comments WHERE id = OLD.id AND parent_id IS NULL AND status <> 'visible');
END;
CREATE VIEW browse_reply_change AS SELECT 0 AS id, 0 AS delta WHERE 0;
CREATE TRIGGER browse_reply_change_apply INSTEAD OF INSERT ON browse_reply_change WHEN NEW.id IS NOT NULL BEGIN
  INSERT INTO browse_replies VALUES (NEW.id, NEW.delta) ON CONFLICT(id) DO UPDATE SET n = n + excluded.n;
  DELETE FROM browse_replies WHERE id = NEW.id AND n = 0;
END;
CREATE TRIGGER browse_reply_insert AFTER INSERT ON comments WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (NEW.status = 'visible') BEGIN
  INSERT INTO browse_reply_change VALUES (NEW.parent_id, 1);
END;
CREATE TRIGGER browse_reply_update AFTER UPDATE OF parent_id, status ON comments
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.parent_id IS NOT NEW.parent_id OR OLD.status IS NOT NEW.status) BEGIN
  INSERT INTO browse_reply_change SELECT OLD.parent_id, -1 WHERE OLD.status = 'visible';
  INSERT INTO browse_reply_change SELECT NEW.parent_id, 1 WHERE NEW.status = 'visible';
END;
CREATE TRIGGER browse_reply_delete AFTER DELETE ON comments WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND (OLD.status = 'visible') BEGIN
  INSERT INTO browse_reply_change VALUES (OLD.parent_id, -1);
END;


-- The compact, published parts index. Only the import finish, moderation and rebuild write it.
CREATE TABLE part_family_browse (
  family TEXT PRIMARY KEY REFERENCES part_families(family) ON DELETE CASCADE,
  content TEXT NOT NULL CHECK (length(CAST(content AS BLOB)) <= 1900000)
);

-- Each entry stores the ID, number, category, p1..p10, c1, return/insertion loss and ports.
-- The aggregate is first built against the live publication statuses, then kept with the family.
-- Explicit floating-point precision preserves keyset and range comparisons at exact boundaries.
CREATE VIEW part_family_browse_source AS
SELECT f.family, (
  WITH family_rows AS MATERIALIZED (
    SELECT p.category,
           json_array(p.item_id, p.sample, p.category,
                      json(CASE WHEN p.p1 IS NOT NULL THEN printf('%!.17g', p.p1) END),
                      json(CASE WHEN p.p2 IS NOT NULL THEN printf('%!.17g', p.p2) END),
                      json(CASE WHEN p.p3 IS NOT NULL THEN printf('%!.17g', p.p3) END),
                      json(CASE WHEN p.p4 IS NOT NULL THEN printf('%!.17g', p.p4) END),
                      json(CASE WHEN p.p5 IS NOT NULL THEN printf('%!.17g', p.p5) END),
                      json(CASE WHEN p.p6 IS NOT NULL THEN printf('%!.17g', p.p6) END),
                      json(CASE WHEN p.p7 IS NOT NULL THEN printf('%!.17g', p.p7) END),
                      json(CASE WHEN p.p8 IS NOT NULL THEN printf('%!.17g', p.p8) END),
                      json(CASE WHEN p.p9 IS NOT NULL THEN printf('%!.17g', p.p9) END),
                      json(CASE WHEN p.p10 IS NOT NULL THEN printf('%!.17g', p.p10) END), p.c1,
                      json(printf('%!.17g', p.rl_min_db)), json(printf('%!.17g', p.il_max_db)), p.ports) AS entry
    FROM parts p CROSS JOIN items i ON i.id = p.item_id AND i.status = 'published'
    WHERE p.family = f.family ORDER BY p.sample
  )
  SELECT json_object(
    'rows', json((SELECT json_group_array(json(entry)) FROM family_rows)),
    'category', json((SELECT json_group_object(category, n) FROM (
      SELECT category, COUNT(*) AS n FROM family_rows GROUP BY category
    ))),
    'choices', json((SELECT json_group_object(spec.value ->> '$.name', json((
      SELECT json_group_array(json_array(json(k), n)) FROM (
        SELECT r.entry -> (CASE spec.value ->> '$.slot'
          WHEN 'c1' THEN 13 ELSE 2 + CAST(substr(spec.value ->> '$.slot', 2) AS INTEGER) END) AS k,
          COUNT(*) AS n FROM family_rows r GROUP BY k HAVING k IS NOT NULL AND k != 'null'
      )
    ))) FROM json_each(f.params) spec WHERE spec.value ->> '$.control' = 'choice'))
  )
) AS content FROM part_families f;

-- A family restored/created with existing published parts needs its browsing data too.
CREATE TRIGGER part_family_browse_insert AFTER INSERT ON part_families
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1 AND NEW.part_count > 0
BEGIN
  INSERT INTO part_family_browse (family, content)
  SELECT family, content FROM part_family_browse_source WHERE family = NEW.family;
END;

-- Official parts are immutable. Hide, restore and remove update visibility in the same transaction.
CREATE TRIGGER part_family_browse_visibility AFTER UPDATE OF status ON items
WHEN (SELECT enabled FROM browse_control WHERE id = 1) = 1
 AND NEW.library = 1 AND (NEW.status = 'published') != (OLD.status = 'published')
BEGIN
  INSERT INTO part_family_browse (family, content)
  SELECT family, content FROM part_family_browse_source WHERE family = (SELECT family FROM parts WHERE item_id = NEW.id)
  ON CONFLICT(family) DO UPDATE SET content = excluded.content WHERE part_family_browse.content IS NOT excluded.content;
  UPDATE part_families SET part_count = (
    SELECT json_array_length(content, '$.rows') FROM part_family_browse WHERE family = part_families.family
  ) WHERE family = (SELECT p.family FROM parts p WHERE p.item_id = NEW.id);
END;

-- Rebuild from the source tables in the transaction that updates the control row.
-- The repeatable 1-to-1 update repairs an active deployment. A 1-to-0 update
-- disarms maintenance for rollback to a Worker that predates this migration.
CREATE TRIGGER browse_rebuild AFTER UPDATE OF enabled ON browse_control
WHEN NEW.enabled = 1 OR OLD.enabled = 0 BEGIN
  DELETE FROM browse_catalog;
  INSERT INTO browse_catalog
    SELECT library, shard, json_group_object(id, json(entry)) FROM browse_catalog_source GROUP BY library, shard;
  DELETE FROM browse_counts;
  INSERT INTO browse_counts
    SELECT scopes.value, c.dimension, c.value, COUNT(*) FROM browse_count_values c
    CROSS JOIN json_each(json_array(c.library, 2)) scopes GROUP BY scopes.value, c.dimension, c.value;
  DELETE FROM browse_makers;
  INSERT INTO browse_makers
    SELECT owner_uid, COUNT(*), SUM(downloads), SUM(like_count) FROM items
    WHERE status = 'published' GROUP BY owner_uid;
  DELETE FROM browse_remixes;
  INSERT INTO browse_remixes
    SELECT remix_of, COUNT(*) FROM items WHERE status = 'published' AND remix_of IS NOT NULL GROUP BY remix_of;
  DELETE FROM browse_follows;
  INSERT INTO browse_follows
    SELECT follower_uid, json_group_object(followee_uid, 1) FROM follows GROUP BY follower_uid;
  DELETE FROM browse_download_days;
  INSERT INTO browse_download_days
    SELECT day, json_group_object(item_id, json(times)) FROM (
      SELECT day, item_id, json_group_array(created_at) AS times FROM download_events
      WHERE day >= date('now', '-7 days') GROUP BY day, item_id
    ) GROUP BY day;
  DELETE FROM browse_makes;
  INSERT INTO browse_makes
    SELECT item_id, COALESCE(agreement, ''), COUNT(*) FROM makes
    WHERE status = 'visible' GROUP BY item_id, COALESCE(agreement, '');
  DELETE FROM browse_collections;
  INSERT INTO browse_collections SELECT collection_id, json_group_object(item_id, added_at)
    FROM browse_collection_source GROUP BY collection_id;
  DELETE FROM browse_replies;
  INSERT INTO browse_replies SELECT parent_id, COUNT(*) FROM comments
    WHERE parent_id IS NOT NULL AND status = 'visible' GROUP BY parent_id;
  DELETE FROM browse_comment_roots;
  INSERT INTO browse_comment_roots SELECT c.item_id, c.id FROM comments c
    WHERE c.parent_id IS NULL AND (c.status = 'visible' OR EXISTS (SELECT 1 FROM browse_replies WHERE id = c.id));

  INSERT INTO part_family_browse (family, content) SELECT family, content FROM part_family_browse_source WHERE true
  ON CONFLICT(family) DO UPDATE SET content = excluded.content WHERE part_family_browse.content IS NOT excluded.content;

  UPDATE part_families SET part_count = (
    SELECT json_array_length(content, '$.rows') FROM part_family_browse WHERE family = part_families.family
  ) WHERE part_count IS NOT (
    SELECT json_array_length(content, '$.rows') FROM part_family_browse WHERE family = part_families.family
  );

  UPDATE part_families SET archive_downloads = (
    SELECT COUNT(*) FROM part_archive_events WHERE family = part_families.family
  ) WHERE archive_downloads != (
    SELECT COUNT(*) FROM part_archive_events WHERE family = part_families.family
  );
END;

-- Populate the first snapshot while the previous Worker can still serve traffic.
UPDATE browse_control SET enabled = 0 WHERE id = 1;
