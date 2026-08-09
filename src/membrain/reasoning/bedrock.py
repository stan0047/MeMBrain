import os
import json
from dataclasses import dataclass
from typing import Optional

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    boto3 = None
    BotoCoreError = Exception
    ClientError = Exception


@dataclass
class ContradictionAssessment:
    """Result of contradiction evaluation.
    
    Attributes:
        contradicts: Whether the evidence contradicts the belief
        reasoning: Human-readable explanation of the assessment
        proposed_confidence: Optional model-proposed confidence (MODEL PROPOSAL only, not authoritative)
    """
    contradicts: bool
    reasoning: str
    proposed_confidence: Optional[float] = None  # MODEL PROPOSAL only, not authoritative
    
    def __post_init__(self):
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
  "contradicts": true|false,
  "reasoning": "concise explanation (1-2 sentences)",
  "proposed_confidence": null|0.0-1.0
}

Do not include any other text, explanation, or formatting."""


class BedrockReasoningClient:
    """Client for evaluating evidence against beliefs using Amazon Bedrock.
    
    This class provides a clean interface for contradiction evaluation.
    All AWS configuration is read from environment variables.
    """
    
    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        system_prompt: Optional[str] = None
    ):
        """Initialize the Bedrock reasoning client.
        
        Args:
            model_id: Bedrock model ID (e.g., 'anthropic.claude-sonnet-4-20250514-v1:0').
                     Defaults to BEDROCK_REASONING_MODEL_ID env var.
            region: AWS region (e.g., 'us-east-1'). Defaults to AWS_REGION env var.
            system_prompt: Custom system prompt. Defaults to built-in prompt.
        """
        self.model_id = model_id or os.getenv("BEDROCK_REASONING_MODEL_ID")
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        
        if not self.model_id:
            raise ConfigurationError(
                "BEDROCK_REASONING_MODEL_ID environment variable is required. "
                "Example: anthropic.claude-sonnet-4-20250514-v1:0"
            )
        
        if not BOTO3_AVAILABLE:
            raise ConfigurationError(
                "boto3 is not installed. Install with: pip install boto3"
            )
        
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=self.region
        )
    
    def _build_prompt(self, belief_statement: str, evidence_content: str) -> str:
        """Build the user prompt for the model."""
        return f"""BELIEF: {belief_statement}

EVIDENCE: {evidence_content}

Does the evidence contradict the belief? Respond with ONLY the JSON object."""
    
    def _build_invoke_prompt(self, belief_statement: str, evidence_content: str) -> str:
        """Build the prompt for InvokeModel API (Anthropic format)."""
        return f"""{self.system_prompt}

Human: {self._build_prompt(belief_statement, evidence_content)}

Assistant:"""
    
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
        
        contradicts = data["contradicts"]
        reasoning = data["reasoning"]
        proposed_confidence = data.get("proposed_confidence")
        
        # Validate types
        if not isinstance(contradicts, bool):
            raise ValidationError(f"'contradicts' must be boolean, got {type(contradicts).__name__}")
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
            proposed_confidence=proposed_confidence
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
        
        # Try Converse API first (newer API)
        try:
            return self._evaluate_with_converse(belief_statement, evidence_content)
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            # If Converse not supported, fall back to InvokeModel
            if error_code in ("ValidationException", "AccessDeniedException", "UnsupportedOperationException"):
                return self._evaluate_with_invoke(belief_statement, evidence_content)
            raise ReasoningError(f"Bedrock API call failed: {e}") from e
        except BotoCoreError as e:
            raise ReasoningError(f"Bedrock API call failed: {e}") from e
    
    def _evaluate_with_converse(self, belief_statement: str, evidence_content: str) -> ContradictionAssessment:
        """Evaluate using the Converse API."""
        prompt = self._build_prompt(belief_statement, evidence_content)
        
        response = self._client.converse(
            modelId=self.model_id,
            messages=[
                {"role": "user", "content": [{"text": prompt}]}
            ],
            system=[{"text": self.system_prompt}],
            inferenceConfig={
                "temperature": 0.0,
                "maxTokens": 500
            }
        )
        
        response_text = response["output"]["message"]["content"][0]["text"]
        return self._parse_response(response_text)
    
    def _evaluate_with_invoke(self, belief_statement: str, evidence_content: str) -> ContradictionAssessment:
        """Evaluate using the InvokeModel API (Anthropic format)."""
        prompt = self._build_invoke_prompt(belief_statement, evidence_content)
        
        # Anthropic request format for InvokeModel
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
        
        response = self._client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(request_body),
            contentType="application/json",
            accept="application/json"
        )
        
        response_body = json.loads(response["body"].read())
        # Anthropic response format: {"content": [{"text": "..."}], ...}
        response_text = response_body["content"][0]["text"]
        return self._parse_response(response_text)


def create_reasoning_client() -> BedrockReasoningClient:
    """Factory function to create a BedrockReasoningClient from environment.
    
    This is the preferred way to instantiate the client in application code.
    
    Returns:
        Configured BedrockReasoningClient instance
        
    Raises:
        ConfigurationError: If required environment variables are not set
    """
    return BedrockReasoningClient()