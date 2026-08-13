-- memBrain Decision Reconsiderations Migration
-- Version: 002
-- Description: Track invalidated decisions that should be reconsidered after supporting belief revisions

CREATE TABLE decision_reconsiderations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id UUID NOT NULL REFERENCES decisions (id) ON DELETE RESTRICT,
    belief_id UUID NOT NULL REFERENCES beliefs (id) ON DELETE RESTRICT,
    revision_id UUID NOT NULL REFERENCES belief_revisions (id) ON DELETE RESTRICT,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'resolved')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at TIMESTAMPTZ
);

CREATE INDEX idx_decision_reconsiderations_decision_id
ON decision_reconsiderations (decision_id);

CREATE INDEX idx_decision_reconsiderations_belief_id
ON decision_reconsiderations (belief_id);

CREATE INDEX idx_decision_reconsiderations_status
ON decision_reconsiderations (status);
