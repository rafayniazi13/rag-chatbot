"""
LLMService is a thin, controlled wrapper around the language model.
It does NOT contain business logic, retrieval logic, or memory logic.
Its only job is to turn structured messages into a model response.
"""

from openai import OpenAI
from anthropic import Anthropic
from app.core.config import settings
from app.core.constants import SYSTEM_PROMPT


class LLMService:
    """
    Unified interface for different LLM providers.
    """
    
    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL
        
        if self.provider == "openai":
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        elif self.provider == "anthropic":
            self.client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
    
    def generate_answer(self, prompt: str, context: str = "") -> str:
        """
        Generate answer using the configured LLM.
        
        Args:
            prompt: User's question
            context: Retrieved context from documents
            
        Returns:
            Generated answer as string
        """
        full_prompt = self._build_prompt(prompt, context)
        
        if self.provider == "openai":
            return self._generate_openai(full_prompt)
        elif self.provider == "anthropic":
            return self._generate_anthropic(full_prompt)
    
    def _build_prompt(self, question: str, context: str) -> str:
        """Build the complete prompt with context."""
        from app.core.constants import RAG_ANSWER_PROMPT
        return RAG_ANSWER_PROMPT.format(context=context, question=question)
    
    def _generate_openai(self, prompt: str) -> str:
        """Generate using OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def _generate_anthropic(self, prompt: str) -> str:
        """Generate using Anthropic Claude API."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return response.content[0].text.strip()
        except Exception as e:
            return f"Error generating answer: {str(e)}"


# Global LLM service instance
llm_service = LLMService()
