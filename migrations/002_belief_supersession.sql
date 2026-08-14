-- memBrain Belief Supersession Migration
-- Version: 002
-- Description: Add supersedes_belief_id to beliefs to record belief generation lineage
-- Establishes the provenance relationship: B2.supersedes_belief_id = B1 where B1 is the
-- historical revised belief replaced by the new active generation B2.

-- ============================================================================
-- BELIEFS: supersession lineage
-- ============================================================================
ALTER TABLE beliefs ADD COLUMN supersedes_belief_id UUID REFERENCES beliefs (id) ON DELETE RESTRICT;

-- Index for lineage/provenance queries (find generations that superseded a belief)
CREATE INDEX idx_beliefs_supersedes_belief_id ON beliefs (supersedes_belief_id);
