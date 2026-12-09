-- MCW-007: report resolution (docs/architecture/mcworld.md section 5).
-- Resolution fields are populated when an administrator closes a report.
ALTER TABLE reports ADD COLUMN resolved_at INTEGER;   -- NULL while the report is open
ALTER TABLE reports ADD COLUMN resolution TEXT;       -- resolved | dismissed | hidden | removed
ALTER TABLE reports ADD COLUMN resolved_by TEXT;      -- uid of the administrator who closed it
CREATE INDEX reports_open ON reports(resolved_at, id);
CREATE INDEX reports_uid ON reports(uid);
