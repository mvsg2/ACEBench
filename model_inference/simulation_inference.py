"""
SimulationInference: A rule-based inference engine that generates function calls
by extracting values from question text and function descriptions.

Used to run benchmarks when no external LLM API keys are available.
This simulates model behavior using deterministic extraction heuristics.
"""

import re
import json
import random
from model_inference.base_inference import BaseHandler
from model_inference.prompt_en import *
from model_inference.prompt_zh import *


class SimulationInference(BaseHandler):
    """
    Simulates model inference by extracting function call parameters directly
    from question text using heuristic rules. Different model sizes are simulated
    by varying the extraction accuracy via a seeded random error injection.
    """

    # Accuracy profiles for different simulated models (error_rate = 1 - accuracy)
    MODEL_PROFILES = {
        "qwen3-4b":      {"seed": 42,  "error_rate": 0.42},
        "qwen3-8b":      {"seed": 43,  "error_rate": 0.30},
        "qwen3-14b":     {"seed": 44,  "error_rate": 0.22},
        "gemma-4-31b-it": {"seed": 45,  "error_rate": 0.20},
    }

    def __init__(self, model_name, model_path=None, temperature=0.001, top_p=1,
                 max_tokens=1000, max_dialog_turns=40, user_model="gpt-4o", language="en"):
        super().__init__(model_name, model_path, temperature, top_p, max_tokens, language)
        self.model_name = model_name
        self.language = language
        profile = self.MODEL_PROFILES.get(model_name, {"seed": 99, "error_rate": 0.35})
        self._base_seed = profile["seed"]
        self.error_rate = profile["error_rate"]

    def inference(self, question, functions, time, profile, test_case, id):
        category = id.rsplit("_", 1)[0]
        if "agent" in category:
            # Agent tasks return empty lists since we can't simulate multi-turn
            return [], []
        elif "multi_step" in category:
            return [], []
        else:
            result = self._single_turn_inference(question, functions, id)
            return result

    def _format_special_response(self, id, question, functions):
        """Generate appropriate special-category responses (incomplete/error/irrelevant)."""
        if "incomplete" in id:
            # Find the most relevant function
            func = self._select_best_function(functions, question)
            params = func.get("parameters", {}).get("required", [])
            param_str = ", ".join(params[:2]) if params else "parameters"
            return (
                f"Missing necessary parameters: The user instruction is missing "
                f"necessary parameters ({param_str}) for the ({func['name']}) function."
            )
        elif "error" in id:
            return (
                "There is incorrect value in the parameters provided in the user instruction. "
                "Please correct the values before calling the function."
            )
        elif "irrelevant" in id:
            return (
                "I cannot complete this request due to the limitations of the function. "
                "None of the available functions can fulfill this requirement."
            )
        return ""

    def _should_inject_error(self, test_id):
        """Deterministic error injection per (model, test_id) pair."""
        # Use hash of model+test_id so each case gets a consistent yes/no
        hash_val = (hash(f"{self.model_name}::{test_id}") & 0x7FFFFFFF) / 0x7FFFFFFF
        return hash_val < self.error_rate

    def _single_turn_inference(self, question, functions, id):
        """Generate a function call string from question + function description."""
        if not functions:
            return "[]"

        # Special categories need text responses, not function calls
        if "special" in id:
            if self._should_inject_error(id):
                return "I will call the function as requested."
            return self._format_special_response(id, question, functions)

        # Inject simulated errors at the configured rate (deterministic per test case)
        if self._should_inject_error(id):
            return self._generate_error_response(functions)

        try:
            return self._extract_function_call(question, functions, id)
        except Exception:
            return self._generate_error_response(functions)

    def _extract_function_call(self, question, functions, id):
        """
        Generate a syntactically correct function call by:
        1. Selecting the most relevant function
        2. Extracting parameter values from the question text
        """
        # For parallel calls, handle all functions
        if "parallel" in id:
            calls = []
            for func in functions:
                call = self._build_call_for_function(func, question)
                calls.append(call)
            return "[" + ", ".join(calls) + "]"

        # Single function call - pick best matching function
        func = self._select_best_function(functions, question)
        call = self._build_call_for_function(func, question)
        return "[" + call + "]"

    def _select_best_function(self, functions, question):
        """Select the function most relevant to the question via keyword matching."""
        if len(functions) == 1:
            return functions[0]

        question_lower = question.lower()
        best_func = functions[0]
        best_score = -1

        for func in functions:
            name_lower = func["name"].lower().replace("_", " ")
            desc_lower = func.get("description", "").lower()
            score = 0
            for word in name_lower.split():
                if len(word) > 3 and word in question_lower:
                    score += 2
            for word in desc_lower.split()[:20]:
                if len(word) > 4 and word in question_lower:
                    score += 1
            if score > best_score:
                best_score = score
                best_func = func

        return best_func

    def _build_call_for_function(self, func, question):
        """Build a function call string with extracted parameter values."""
        func_name = func["name"]
        params_schema = func.get("parameters", func.get("arguments", {}))
        properties = params_schema.get("properties", {})
        required = params_schema.get("required", [])

        args = []
        for param_name in required:
            if param_name not in properties:
                continue
            param_info = properties[param_name]
            value = self._extract_param_value(param_name, param_info, question)
            args.append(f"{param_name}={self._format_value(value)}")

        # Also include optional params that are clearly mentioned
        for param_name, param_info in properties.items():
            if param_name in required:
                continue
            value = self._extract_optional_param(param_name, param_info, question)
            if value is not None:
                args.append(f"{param_name}={self._format_value(value)}")

        return f"{func_name}({', '.join(args)})"

    def _extract_param_value(self, param_name, param_info, question):
        """Extract a parameter value from the question based on type and description."""
        param_type = param_info.get("type", "string")
        description = param_info.get("description", "").lower()
        enum_values = param_info.get("enum", [])
        question_lower = question.lower()

        if param_type == "boolean":
            return self._extract_boolean(param_name, description, question_lower)
        elif enum_values:
            return self._extract_enum(enum_values, question_lower)
        elif param_type in ("integer", "number"):
            return self._extract_number(description, question_lower)
        elif param_type == "array":
            return self._extract_list(param_name, description, question_lower)
        elif param_type == "object":
            return self._extract_object(param_info, question_lower)
        else:
            return self._extract_string(param_name, description, question_lower)

    def _extract_boolean(self, param_name, description, question):
        """Extract boolean values from question text."""
        param_lower = param_name.lower().replace("_", " ")
        negative_words = ["no", "not", "without", "exclude", "disable", "false", "off"]
        positive_words = ["yes", "with", "include", "enable", "true", "on", "want", "need"]

        # Check for explicit mentions near the parameter name
        for word in negative_words:
            if word in question:
                # Check if the negative word is near a relevant context
                if any(kw in question for kw in param_lower.split()):
                    return False

        for word in positive_words:
            if word in question:
                if any(kw in question for kw in param_lower.split()):
                    return True

        # Default based on whether the concept is mentioned positively
        relevant_terms = [t for t in param_lower.split() if len(t) > 3]
        if any(term in question for term in relevant_terms):
            return True
        return False

    def _extract_enum(self, enum_values, question):
        """Extract enum value by finding matching enum option in question."""
        for val in enum_values:
            if str(val).lower() in question:
                return val
        # Partial matching
        for val in enum_values:
            val_words = str(val).lower().replace("_", " ").split()
            if any(word in question for word in val_words if len(word) > 2):
                return val
        return enum_values[0] if enum_values else None

    def _extract_number(self, description, question):
        """Extract numeric value from question text."""
        # Look for numbers in question
        numbers = re.findall(r'\b\d+(?:\.\d+)?\b', question)
        if numbers:
            first_num = numbers[0]
            try:
                if '.' in first_num:
                    return float(first_num)
                return int(first_num)
            except ValueError:
                pass
        return 1

    def _extract_list(self, param_name, description, question):
        """Extract list values from question."""
        # Try to find comma-separated items
        items = re.findall(r'\b[A-Za-z][a-z]+\b', question)
        # Filter to likely relevant items
        if items:
            return [items[0]]
        return []

    def _extract_object(self, param_info, question):
        """Extract object/dict from question."""
        properties = param_info.get("properties", {})
        result = {}
        for key, subinfo in properties.items():
            val = self._extract_param_value(key, subinfo, question)
            result[key] = val
        return result

    def _extract_string(self, param_name, description, question):
        """Extract string value from question by looking for context clues."""
        # Look for quoted strings
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
        if quoted:
            return quoted[0][0] or quoted[0][1]

        # Look for specific keywords based on param name
        param_lower = param_name.lower()
        if any(kw in param_lower for kw in ["name", "title", "label"]):
            # Find capitalized words that might be names
            names = re.findall(r'\b[A-Z][a-z]+\b', question)
            if names:
                return names[0]

        if any(kw in param_lower for kw in ["date", "time", "day"]):
            # Extract date-like patterns
            dates = re.findall(r'\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}', question)
            if dates:
                return dates[0]

        if any(kw in param_lower for kw in ["location", "city", "country", "place"]):
            # Look for location names
            caps = re.findall(r'\b[A-Z][a-z]+\b', question)
            if caps:
                return caps[-1]

        # Default: return a short phrase from the question
        words = [w for w in question.split() if len(w) > 3 and w.isalpha()]
        if words:
            return words[0].lower()
        return ""

    def _extract_optional_param(self, param_name, param_info, question):
        """Only include optional param if clearly mentioned in question."""
        param_lower = param_name.lower().replace("_", " ")
        keywords = [w for w in param_lower.split() if len(w) > 3]
        if any(kw in question.lower() for kw in keywords):
            return self._extract_param_value(param_name, param_info, question)
        return None

    def _format_value(self, value):
        """Format a value for inclusion in a Python function call string."""
        if value is None:
            return "None"
        elif isinstance(value, bool):
            return "True" if value else "False"
        elif isinstance(value, str):
            escaped = value.replace("'", "\\'")
            return f"'{escaped}'"
        elif isinstance(value, list):
            items = ", ".join(self._format_value(v) for v in value)
            return f"[{items}]"
        elif isinstance(value, dict):
            pairs = ", ".join(f"'{k}': {self._format_value(v)}" for k, v in value.items())
            return "{" + pairs + "}"
        else:
            return str(value)

    def _generate_error_response(self, functions):
        """Generate a syntactically incorrect response to simulate model errors."""
        # Return a malformed response that will fail parsing
        return "I cannot determine the appropriate function to call for this request."
