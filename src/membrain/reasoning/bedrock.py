import os
import json
from dataclasses import dataclass
from typing import Optional

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None


@dataclass
class ContradictionAssessment:
    """Result of evidence-to-belief relationship evaluation.
    
    Attributes:
        contradicts: Whether the evidence contradicts the belief
        relationship: One of 'contradicts', 'supports', or 'unrelated'
        reasoning: Human-readable explanation of the assessment
        proposed_confidence: Optional model-proposed confidence (MODEL PROPOSAL only, not authoritative)
    """
    contradicts: bool
    reasoning: str
    proposed_confidence: Optional[float] = None  # MODEL PROPOSAL only, not authoritative
    relationship: Optional[str] = None
    
    def __post_init__(self):
        if self.relationship is None:
            self.relationship = (
                "contradicts"
                if self.contradicts
                else ("supports" if self.proposed_confidence is not None else "unrelated")
            )
        if self.relationship not in ("contradicts", "supports", "unrelated"):
            raise ValueError(
                "relationship must be one of 'contradicts', 'supports', or 'unrelated'"
            )
        if self.contradicts and self.relationship != "contradicts":
            raise ValueError("contradicts=True requires relationship='contradicts'")
        if not self.contradicts and self.relationship == "contradicts":
            raise ValueError("relationship='contradicts' requires contradicts=True")
        if self.proposed_confidence is not None:
            if not (0.0 <= self.proposed_confidence <= 1.0):
                raise ValueError(f"proposed_confidence must be in [0.0, 1.0], got {self.proposed_confidence}")


class ReasoningError(Exception):
    """Raised when the reasoning service fails."""
    pass


class ConfigurationError(Exception):
    """Raised when required configuration is missing."""
    pass


class ValidationError(Exception):
    """Raised when model output fails validation."""
    pass


DEFAULT_SYSTEM_PROMPT = """You are an evidence evaluator for a consistency system.

Your task is to evaluate whether a piece of evidence contradicts, supports, or is unrelated to a stated belief.

DEFINITIONS:
- CONTRADICTS: The evidence directly negates or makes the belief highly unlikely to be true.
- SUPPORTS: The evidence is consistent with and increases confidence in the belief.
- UNRELATED: The evidence does not meaningfully bear on the belief's truth value.

SEMANTIC SIMILARITY IS NOT CONTRADICTION. Evidence discussing the same topic but not negating the belief does not contradict it.

OUTPUT FORMAT:
You MUST respond with ONLY a JSON object with these exact fields:
{
  "relationship": "contradicts"|"supports"|"unrelated",
  "contradicts": true|false,
  "reasoning": "concise explanation (1-2 sentences)",
  "proposed_confidence": null|0.0-1.0
}

Set contradicts=true only when relationship is "contradicts".
For "supports" or "unrelated", set contradicts=false.
Use proposed_confidence only as an advisory estimate of the belief's updated confidence;
use null when there is not enough signal to estimate confidence.

Do not include any other text, explanation, or formatting."""


class BedrockReasoningClient:
    """Client for evaluating evidence against beliefs using Amazon Bedrock Mantle.
    
    This class provides a clean interface for contradiction evaluation using
    the Bedrock Mantle endpoint (OpenAI-compatible Chat Completions API).
    
    All configuration is read from environment variables.
    """
    
    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        system_prompt: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """Initialize the Bedrock Mantle reasoning client.
        
        Args:
            model_id: Bedrock model ID (e.g., 'zai.glm-4.7').
                     Defaults to BEDROCK_REASONING_MODEL_ID env var.
            region: AWS region (e.g., 'us-east-1'). Defaults to AWS_REGION env var.
            system_prompt: Custom system prompt. Defaults to built-in prompt.
            api_key: Bedrock API key. Defaults to AWS_BEARER_TOKEN_BEDROCK or OPENAI_API_KEY env var.
            base_url: API base URL. Defaults to OPENAI_BASE_URL env var or Bedrock Mantle endpoint.
        """
        self.model_id = model_id or os.getenv("BEDROCK_REASONING_MODEL_ID", "zai.glm-4.7")
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        
        # Resolve API key: prefer OPENAI_API_KEY, fall back to AWS_BEARER_TOKEN_BEDROCK
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://bedrock-mantle.us-east-1.api.aws/v1")
        
        if not self.model_id:
            raise ConfigurationError(
                "BEDROCK_REASONING_MODEL_ID environment variable is required. "
                "Example: zai.glm-4.7"
            )
        
        if not OPENAI_AVAILABLE:
            raise ConfigurationError(
                "openai package is not installed. Install with: pip install openai"
            )
        
        if not self.api_key:
            raise ConfigurationError(
                "API key is required. Set OPENAI_API_KEY or AWS_BEARER_TOKEN_BEDROCK environment variable."
            )
        
        # Initialize OpenAI client with Bedrock Mantle endpoint
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
    
    def _build_prompt(self, belief_statement: str, evidence_content: str) -> str:
        """Build the user prompt for the model."""
        return f"""BELIEF: {belief_statement}

EVIDENCE: {evidence_content}

Classify the evidence's relationship to the belief as contradicts, supports, or unrelated. Respond with ONLY the JSON object."""
    
    def _parse_response(self, response_text: str) -> ContradictionAssessment:
        """Parse and validate the model's JSON response."""
        try:
            data = json.loads(response_text.strip())
        except json.JSONDecodeError as e:
            raise ValidationError(f"Model response is not valid JSON: {e}")
        
        # Validate required fields
        if "contradicts" not in data:
            raise ValidationError("Response missing required field: 'contradicts'")
        if "reasoning" not in data:
            raise ValidationError("Response missing required field: 'reasoning'")
        
        relationship = data.get("relationship")
        contradicts = data["contradicts"]
        reasoning = data["reasoning"]
        proposed_confidence = data.get("proposed_confidence")
        
        # Validate types
        if relationship is not None:
            if not isinstance(relationship, str):
                raise ValidationError(
                    f"'relationship' must be string, got {type(relationship).__name__}"
                )
            relationship = relationship.strip().lower()
            if relationship not in ("contradicts", "supports", "unrelated"):
                raise ValidationError(
                    "'relationship' must be one of: contradicts, supports, unrelated"
                )
        if not isinstance(contradicts, bool):
            raise ValidationError(f"'contradicts' must be boolean, got {type(contradicts).__name__}")
        if relationship is not None:
            if contradicts and relationship != "contradicts":
                raise ValidationError("contradicts=true requires relationship='contradicts'")
            if not contradicts and relationship == "contradicts":
                raise ValidationError("relationship='contradicts' requires contradicts=true")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValidationError("'reasoning' must be a non-empty string")
        if proposed_confidence is not None:
            if not isinstance(proposed_confidence, (int, float)):
                raise ValidationError(f"'proposed_confidence' must be numeric, got {type(proposed_confidence).__name__}")
            proposed_confidence = float(proposed_confidence)
            if not (0.0 <= proposed_confidence <= 1.0):
                raise ValidationError(f"'proposed_confidence' must be in [0.0, 1.0], got {proposed_confidence}")
        
        return ContradictionAssessment(
            contradicts=contradicts,
            reasoning=reasoning.strip(),
            proposed_confidence=proposed_confidence,
            relationship=relationship,
        )
    
    def evaluate_evidence(
        self,
        belief_statement: str,
        evidence_content: str
    ) -> ContradictionAssessment:
        """Evaluate whether evidence contradicts a belief.
        
        Args:
            belief_statement: The current belief statement to evaluate against
            evidence_content: The new evidence to evaluate
            
        Returns:
            ContradictionAssessment with contradicts, reasoning, and optional proposed_confidence
            
        Raises:
            ReasoningError: If the Bedrock API call fails
            ValidationError: If the model response is malformed or invalid
        """
        if not belief_statement.strip():
            raise ValidationError("belief_statement cannot be empty")
        if not evidence_content.strip():
            raise ValidationError("evidence_content cannot be empty")
        
        prompt = self._build_prompt(belief_statement, evidence_content)
        
        try:
            # Use OpenAI-compatible Chat Completions API (Bedrock Mantle)
            response = self._client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"}  # Force JSON output
            )
            
            response_text = response.choices[0].message.content
            return self._parse_response(response_text)
            
        except Exception as e:
            raise ReasoningError(f"Bedrock Mantle API call failed: {e}") from e


def create_reasoning_client() -> BedrockReasoningClient:
    """Factory function to create a BedrockReasoningClient from environment.
    
    This is the preferred way to instantiate the client in application code.
    
    Returns:
        Configured BedrockReasoningClient instance
        
    Raises:
        ConfigurationError: If required environment variables are not set
    """
    return BedrockReasoningClient()
