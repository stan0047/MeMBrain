-- memBrain Initial Schema Migration
-- Version: 001
-- Description: Create core tables for beliefs, evidence, revisions, decisions, dependencies, and actions
-- Vector dimension: 1024 (matches Amazon Titan Text Embeddings V2)
-- ============================================================================
-- BELIEFS
-- Canonical epistemic state: what the system currently believes
-- ============================================================================
CREATE TABLE beliefs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    statement TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (
        confidence >= 0.0
        AND confidence <= 1.0
    ),
    status TEXT NOT NULL CHECK (status IN ('active', 'revised')),
    version INT NOT NULL DEFAULT 1,
    embedding VECTOR(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Index for belief lookup by status (common filter)
CREATE INDEX idx_beliefs_status ON beliefs (status);
-- Cosine-optimized vector index for semantic similarity search
-- Uses vector_cosine_ops opclass for <=> (cosine distance) operator
CREATE VECTOR INDEX idx_beliefs_embedding_cosine ON beliefs (embedding vector_cosine_ops);
-- ============================================================================
-- EVIDENCE
-- Provenance-preserving observations supporting or contradicting beliefs
-- ============================================================================
CREATE TABLE evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    belief_id UUID NOT NULL REFERENCES beliefs (id) ON DELETE RESTRICT,
    content TEXT NOT NULL,
    supports BOOLEAN NOT NULL,
    source TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Index for finding evidence by belief
CREATE INDEX idx_evidence_belief_id ON evidence (belief_id);
-- ============================================================================
-- BELIEF_REVISIONS
-- Immutable audit trail of how belief state changed over time
-- ============================================================================
CREATE TABLE belief_revisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    belief_id UUID NOT NULL REFERENCES beliefs (id) ON DELETE RESTRICT,
    evidence_id UUID NOT NULL REFERENCES evidence (id) ON DELETE RESTRICT,
    previous_confidence DOUBLE PRECISION NOT NULL CHECK (
        previous_confidence >= 0.0
        AND previous_confidence <= 1.0
    ),
    new_confidence DOUBLE PRECISION NOT NULL CHECK (
        new_confidence >= 0.0
        AND new_confidence <= 1.0
    ),
    previous_status TEXT NOT NULL CHECK (previous_status IN ('active', 'revised')),
    new_status TEXT NOT NULL CHECK (new_status IN ('active', 'revised')),
    reason TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Index for revision history by belief
CREATE INDEX idx_belief_revisions_belief_id ON belief_revisions (belief_id);
-- ============================================================================
-- DECISIONS
-- Proposed or approved actions that explicitly depend on beliefs
-- State machine: proposed -> approved -> executed, or proposed -> invalid
-- ============================================================================
CREATE TABLE decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    description TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('proposed', 'approved', 'invalid', 'executed')
    ),
    created_by_agent TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Index for decision lookup by status (common filter)
CREATE INDEX idx_decisions_status ON decisions (status);
-- ============================================================================
-- DEPENDENCIES
-- Explicit links connecting decisions to the beliefs they rely upon
-- Basis of Counterfactual Blast Radius
-- ============================================================================
CREATE TABLE dependencies (
    belief_id UUID NOT NULL REFERENCES beliefs (id) ON DELETE RESTRICT,
    decision_id UUID NOT NULL REFERENCES decisions (id) ON DELETE RESTRICT,
    dependency_type TEXT NOT NULL DEFAULT 'depends_on',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (belief_id, decision_id)
);
-- Index for finding decisions by belief (blast radius queries)
CREATE INDEX idx_dependencies_belief_id ON dependencies (belief_id);
-- Index for finding beliefs by decision
CREATE INDEX idx_dependencies_decision_id ON dependencies (decision_id);
-- ============================================================================
-- ACTIONS
-- Executable consequences of decisions with authorization boundary
-- ============================================================================
CREATE TABLE actions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id UUID NOT NULL REFERENCES decisions (id) ON DELETE RESTRICT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'executed', 'failed')),
    execution_ref TEXT,
    executed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Index for action lookup by decision
CREATE INDEX idx_actions_decision_id ON actions (decision_id);
-- Index for action status
CREATE INDEX idx_actions_status ON actions (status);