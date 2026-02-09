"""
Domain Classification Service - Automatically determines document domain.

Uses either:
1. Keyword-based heuristic (fast, free)
2. LLM-based classification (accurate, costs ~$0.0001 per call)
"""
from typing import Literal
from app.services.llm_service import llm_service
from app.core.config import settings


class DomainClassifier:
    """
    Classifies documents into academic or technical domains.
    """
    
    def __init__(self, method: str = "hybrid"):
        """
        Args:
            method: 'heuristic', 'llm', or 'hybrid' (tries heuristic first)
        """
        self.method = method
        
        # Keyword lists for heuristic classification
        self.academic_keywords = [
            'student', 'course', 'syllabus', 'lecture', 'exam', 'assignment',
            'attendance', 'grade', 'gpa', 'cgpa', 'semester', 'university',
            'college', 'professor', 'research', 'thesis', 'dissertation',
            'enrollment', 'tuition', 'scholarship', 'degree', 'bachelor',
            'master', 'phd', 'academic', 'curriculum', 'credit hours'
        ]
        
        self.technical_keywords = [
            'api', 'function', 'class', 'method', 'variable', 'code',
            'programming', 'software', 'development', 'deployment', 'docker',
            'database', 'server', 'endpoint', 'authentication', 'algorithm',
            'framework', 'library', 'package', 'module', 'syntax', 'error',
            'debug', 'compile', 'runtime', 'install', 'configuration',
            'architecture', 'protocol', 'interface', 'repository', 'git'
        ]
    
    def classify(self, text: str, filename: str = "") -> Literal["academic", "technical"]:
        """
        Classify document into academic or technical domain.
        
        Args:
            text: Document content (first ~500 chars is enough)
            filename: Optional filename for additional context
            
        Returns:
            'academic' or 'technical'
        """
        if self.method == "heuristic":
            return self._classify_heuristic(text, filename)
        elif self.method == "llm":
            return self._classify_llm(text)
        else:  # hybrid
            # Try heuristic first
            result, confidence = self._classify_heuristic_with_confidence(text, filename)
            
            # If confidence is low, use LLM
            if confidence < 0.6:
                return self._classify_llm(text)
            return result
    
    def _classify_heuristic(self, text: str, filename: str = "") -> Literal["academic", "technical"]:
        """Simple keyword-based classification."""
        result, _ = self._classify_heuristic_with_confidence(text, filename)
        return result
    
    def _classify_heuristic_with_confidence(
        self, 
        text: str, 
        filename: str = ""
    ) -> tuple[Literal["academic", "technical"], float]:
        """
        Keyword-based classification with confidence score.
        
        Returns:
            (domain, confidence) where confidence is 0-1
        """
        # Combine text and filename for analysis
        content = (text[:1000] + " " + filename).lower()
        
        # Count keyword matches
        academic_count = sum(1 for kw in self.academic_keywords if kw in content)
        technical_count = sum(1 for kw in self.technical_keywords if kw in content)
        
        total_count = academic_count + technical_count
        
        # If no keywords found, default to technical (conservative)
        if total_count == 0:
            return "technical", 0.3
        
        # Calculate confidence
        confidence = max(academic_count, technical_count) / total_count
        
        if academic_count > technical_count:
            return "academic", confidence
        else:
            return "technical", confidence
    
    def _classify_llm(self, text: str) -> Literal["academic", "technical"]:
        """
        Use LLM to classify document domain.
        
        More accurate but costs ~$0.0001 per call.
        """
        # Take first 500 characters (enough for classification)
        sample = text[:500]
        
        prompt = f"""Classify the following document as either "academic" or "technical".

Academic documents: course materials, syllabi, handbooks, policies, assignments, research papers
Technical documents: API docs, programming guides, software manuals, deployment guides, technical specifications

Document sample:
{sample}

Respond with ONLY one word: "academic" or "technical"
"""
        
        try:
            response = llm_service.client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,  # Deterministic
                max_tokens=5      # Just need one word
            )
            
            answer = response.choices[0].message.content.strip().lower()
            
            # Validate response
            if "academic" in answer:
                return "academic"
            elif "technical" in answer:
                return "technical"
            else:
                # Fallback to technical if unclear
                return "technical"
                
        except Exception as e:
            print(f"LLM classification error: {e}")
            # Fallback to heuristic
            return self._classify_heuristic(text)


# Global classifier instance (using hybrid method)
domain_classifier = DomainClassifier(method="hybrid")
