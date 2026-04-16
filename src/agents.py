"""
Agent nodes for the Dean-Teacher-Student (DTS) Socratic pipeline.
Each node represents a unique actor in the dialogue synthesis.
"""

import os
import re
import time
import random
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any
from langchain_google_genai import ChatGoogleGenerativeAI
from .state import DTSState


def _read_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer env var safely; fall back to default on invalid values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    print(f"⚠️ Invalid {name}={raw!r}; using default {default}.")
    return default


DEFAULT_LLM_TIMEOUT_SECONDS = _read_positive_int_env("DTS_LLM_TIMEOUT_SECONDS", 45)
LLM_TIMEOUT_SECONDS_BY_LABEL = {
    "student": _read_positive_int_env("DTS_TIMEOUT_STUDENT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS),
    "teacher": _read_positive_int_env("DTS_TIMEOUT_TEACHER_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS),
    "dean_turn": _read_positive_int_env("DTS_TIMEOUT_DEAN_TURN_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS),
    "dean_final": _read_positive_int_env("DTS_TIMEOUT_DEAN_FINAL_SECONDS", 60),
}

STUDENT_CONTEXT_TURNS = _read_positive_int_env("DTS_CONTEXT_STUDENT_TURNS", 6)
TEACHER_CONTEXT_TURNS = _read_positive_int_env("DTS_CONTEXT_TEACHER_TURNS", 8)
FORCE_LIGHTBULB_AFTER_STUDENT_TURN = _read_positive_int_env(
    "DTS_FORCE_LIGHTBULB_AFTER_STUDENT_TURN", 6
)
MAX_STUDENT_TURNS = _read_positive_int_env("DTS_MAX_STUDENT_TURNS", 6)


# Initialize the Gemini LLM
def get_llm():
    """Initialize ChatGoogleGenerativeAI with model from GEMINI_MODEL env var."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set in .env file")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0.7)


def get_llm_for_node(node_type: str):
    """Initialize ChatGoogleGenerativeAI with per-node model selection from env vars.
    
    Args:
        node_type: One of 'student', 'teacher', or 'dean'
    
    Returns:
        ChatGoogleGenerativeAI instance with appropriate model for the node.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set in .env file")
    
    # Try per-node env var first, fall back to GEMINI_MODEL, then to default.
    # The final Dean review can use its own override if provided.
    env_var_name = f"DTS_MODEL_{node_type.upper()}"
    model_name = os.getenv(env_var_name) or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    model_name = model_name.strip()
    
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0.7)


def invoke_with_retry(
    llm: ChatGoogleGenerativeAI,
    prompt: str,
    max_retries: int = 4,
    request_timeout_seconds: int | None = None,
    call_label: str = "llm",
) -> Any:
    """Invoke LLM with transient-error retries using exponential backoff and hard per-call timeout."""
    timeout_seconds = request_timeout_seconds or LLM_TIMEOUT_SECONDS_BY_LABEL.get(
        call_label,
        DEFAULT_LLM_TIMEOUT_SECONDS,
    )

    for attempt in range(1, max_retries + 1):
        attempt_start = time.perf_counter()
        captured_exception: Exception | None = None
        try:
            # Guard against indefinitely hanging API calls.
            executor = ThreadPoolExecutor(max_workers=1)
            future = None
            try:
                future = executor.submit(llm.invoke, prompt)
                result = future.result(timeout=timeout_seconds)
            finally:
                # Do not block on executor shutdown after timeout; this avoids inflated elapsed times.
                if future is not None and not future.done():
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)

            elapsed = time.perf_counter() - attempt_start
            print(
                f"⏱️ [LLM:{call_label}] success attempt {attempt}/{max_retries} "
                f"in {elapsed:.2f}s (prompt_chars={len(prompt)})"
            )
            return result
        except FuturesTimeoutError as e:
            err_text = "timeout"
            captured_exception = e
        except Exception as e:
            err_text = str(e).lower()
            captured_exception = e

        elapsed = time.perf_counter() - attempt_start

        try:
            is_transient = any(
                token in err_text
                for token in [
                    "503",
                    "504",
                    "429",
                    "unavailable",
                    "resource exhausted",
                    "deadline exceeded",
                    "timeout",
                ]
            )

            print(
                f"⏱️ [LLM:{call_label}] failure attempt {attempt}/{max_retries} "
                f"after {elapsed:.2f}s, transient={is_transient}, err='{err_text[:160]}'"
            )

            if (not is_transient) or attempt == max_retries:
                if err_text == "timeout":
                    raise TimeoutError(
                        f"LLM invocation timed out after {timeout_seconds}s "
                        f"(attempt {attempt}/{max_retries}, node={call_label})"
                    )
                if captured_exception is not None:
                    raise captured_exception
                raise RuntimeError(f"LLM invocation failed without exception context (node={call_label}).")

            sleep_seconds = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            print(f"⏳ [LLM:{call_label}] backing off for {sleep_seconds:.2f}s before retry.")
            time.sleep(sleep_seconds)
        except Exception:
            raise


def is_review_only_mode(state: DTSState) -> bool:
    """Return True when Dean should only run once at the end of the conversation."""
    mode = (state.get("dean_mode") or "per_turn").strip().lower()
    return mode == "review_only"


def _should_terminate_from_end_token(state: DTSState) -> bool:
    """Allow termination only when latest student situation is the lightbulb state (6)."""
    return (state.get("last_student_situation") or "") == "(6)"


def _get_primary_correct_choice_label(state: DTSState) -> str:
    """Get a best-effort correct answer label (A/B/C/D) for convergence fallback."""
    labels = state.get("correct_answer_labels") or []
    if isinstance(labels, list):
        for raw in labels:
            text = str(raw).strip().upper()
            match = re.search(r"\b([ABCD])\b", text)
            if match:
                return match.group(1)

    correct_answer_text = str(state.get("correct_answer", ""))
    match = re.search(r"choice\s*([ABCD])", correct_answer_text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return "A"


def _student_turn_count(state: DTSState) -> int:
    """Count student turns from canonical history."""
    return sum(1 for item in state.get("history", []) if item.get("role") == "student")


def _get_latest_student_message(state: DTSState) -> str:
    """Return the latest student utterance from canonical history."""
    for item in reversed(state.get("history", [])):
        if item.get("role") == "student":
            return str(item.get("content", "")).strip()
    return ""


def _extract_choice_label_from_text(text: str) -> str | None:
    """Extract an answer choice label (A/B/C/D) from free-form student text."""
    if not text:
        return None

    patterns = [
        r"\bchoice\s*([ABCD])\b",
        r"\banswer\s*(?:is|=|:)?\s*([ABCD])\b",
        r"\b(?:pick|picked|choose|chose|select|selected)\s*([ABCD])\b",
        r"\b([ABCD])\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def _student_explicitly_stated_correct_choice(state: DTSState) -> bool:
    """Return True when latest student turn explicitly states the correct choice label."""
    latest_student = _get_latest_student_message(state)
    student_label = _extract_choice_label_from_text(latest_student)
    if not student_label:
        return False

    correct_label = _get_primary_correct_choice_label(state)
    return student_label == correct_label


def _extract_json_object(text: str) -> dict | None:
    """Best-effort extraction of a JSON object from model output."""
    if not text:
        return None

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None

    return None


def _coerce_model_content_to_text(content: Any) -> str:
    """Normalize model content into plain text across string/list/dict payload shapes."""
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    chunks.append(item.strip())
                continue

            if isinstance(item, dict):
                text_part = item.get("text")
                if isinstance(text_part, str) and text_part.strip():
                    chunks.append(text_part.strip())
                    continue

            fallback = str(item).strip()
            if fallback:
                chunks.append(fallback)

        return "\n".join(chunks).strip()

    if isinstance(content, dict):
        text_part = content.get("text")
        if isinstance(text_part, str):
            return text_part.strip()
        try:
            return json.dumps(content, ensure_ascii=False).strip()
        except Exception:
            return str(content).strip()

    return str(content).strip()


TEACHER_FEWSHOT_BY_SITUATION = {
    "(1)": """ 
(SITUATION 1)
#Problem: A common assumption among art historians is that the invention of photography in the mid-nineteenth century displaced the painted portrait in the public consciousness. The diminishing popularity of the portrait miniature, which coincided with the rise of photography, seems to support this claim. However, photography’s impact on the portrait miniature may be overstated. Although records from art exhibitions in the Netherlands from 1820 to 1892 show a decrease in the number of both full-sized and miniature portraits submitted, this trend was established before the invention of photography. 
Based on the text, what can be concluded about the diminishing popularity of the portrait miniature in the nineteenth century?
A) Factors other than the rise of photography may be more directly responsible for the portrait miniature’s decline.
B) Although portrait miniatures became less common than photographs, they were widely regarded as having more artistic merit.
C) The popularity of the portrait miniature likely persisted for longer than art historians have assumed.
D) As demand for portrait miniatures decreased, portrait artists likely shifted their creative focus to photography.
#Steps: [Step 1] Identify the common assumption made by art historians. \n [Step 2] Identify the timeline of the counter-evidence the author provides from the Netherlands. \n [Step 3] Draw a logical conclusion based on that timeline.
#Dialogue:
[Teacher]: Let's look at the first two sentences. What do art historians usually assume about the portrait miniature's decline?
[Student]: It says the decline "coincided with the rise of photography." So photography definitely caused it, which makes me think the answer is D, that the artists shifted to photography instead.
#Response:
[Teacher]: You correctly noticed that the decline happened at the same time as the rise of photography! However, let's keep reading. Look at the very next sentence starting with the word "However". Does the author agree with this common assumption that photography is the main cause, or is the author arguing against it?
""", 
    "(2)": """
    #SITUATION (2) Logic Confusion
#Problem: A common assumption among art historians is that the invention of photography in the mid-nineteenth century displaced the painted portrait in the public consciousness. The diminishing popularity of the portrait miniature, which coincided with the rise of photography, seems to support this claim. However, photography’s impact on the portrait miniature may be overstated. Although records from art exhibitions in the Netherlands from 1820 to 1892 show a decrease in the number of both full-sized and miniature portraits submitted, this trend was established before the invention of photography. 
Based on the text, what can be concluded about the diminishing popularity of the portrait miniature in the nineteenth century?
A) Factors other than the rise of photography may be more directly responsible for the portrait miniature’s decline.
B) Although portrait miniatures became less common than photographs, they were widely regarded as having more artistic merit.
C) The popularity of the portrait miniature likely persisted for longer than art historians have assumed.
D) As demand for portrait miniatures decreased, portrait artists likely shifted their creative focus to photography.
#Steps: [Step 1] Identify the common assumption made by art historians. \n [Step 2] Identify the timeline of the counter-evidence the author provides from the Netherlands. \n [Step 3] Draw a logical conclusion based on that timeline.
#Dialogue:
[Teacher]: Let's look at the evidence the author provides from the Netherlands. According to the last sentence, when did the trend of decreasing portrait submissions actually begin?
[Student]: It says the trend was established before the invention of photography. But I don't get how that leads to choice A. If photography wasn't invented yet, the text doesn't tell us what actually caused the decline. How can we choose an answer if we don't know the cause?
#Response:
[Teacher]: That is a brilliant logical observation—the text doesn't tell us exactly what caused the decline! But let's look closely at what choice A actually says. Does choice A claim to know the exact cause, or does it simply state that factors other than photography must be responsible? Think about it: if the decline started before photography even existed, could photography be the main cause? 
""",
    "(3)": """
    #SITUATION (3) Distractor Trap
#Problem: Marta Coll and colleagues’ 2010 Mediterranean Sea biodiversity census reported approximately 17,000 species, nearly double the number reported in Carlo Bianchi and Carla Morri’s 2000 census—a difference only partly attributable to the description of new invertebrate species in the interim. Another factor is that the morphological variability of microorganisms is poorly understood compared to that of vertebrates, invertebrates, plants, and algae, creating uncertainty about how to evaluate microorganisms as species. Researchers’ decisions on such matters therefore can be highly consequential. Indeed, the two censuses reported similar counts of vertebrate, plant, and algal species, suggesting that ______
Which choice most logically completes the text?
A) Coll and colleagues reported a much higher number of species than Bianchi and Morri did largely due to the inclusion of invertebrate species that had not been described at the time of Bianchi and Morri’s census.
B) some differences observed in microorganisms may have been treated as variations within species by Bianchi and Morri but treated as indicative of distinct species by Coll and colleagues.
C) Bianchi and Morri may have been less sensitive to the degree of morphological variation displayed within a typical species of microorganism than Coll and colleagues were.
D) the absence of clarity regarding how to differentiate among species of microorganisms may have resulted in Coll and colleagues underestimating the number of microorganism species.
#Steps: [Step 1] Identify the core question: why did the two censuses report such different total species counts? \n [Step 2] Review the passage to see if the "new invertebrate species" fully explains the difference. \n [Step 3] Identify the other factor mentioned regarding microorganisms and match it to an answer choice.
#Dialogue:
[Teacher]: Let's look at the first paragraph. The text mentions that new invertebrate species were described between the two studies. Does the author say this completely explains the difference in the numbers?
[Student]: I think so! The text says the difference is "attributable to the description of new invertebrate species." So the answer must be A, because choice A perfectly matches that detail.
#Response:
[Teacher]: You correctly spotted that both the text and choice A mention the new invertebrate species! But let's read that specific sentence in the text very carefully. It says the difference is "only partly attributable" to those new species. If it is only a partial explanation, there must be another major reason for the difference. What does the very next sentence say is poorly understood?
""",
    "(4)": """
    #SITUATION (4) Knowledge Gap
    #Problem: Marta Coll and colleagues’ 2010 Mediterranean Sea biodiversity census reported approximately 17,000 species, nearly double the number reported in Carlo Bianchi and Carla Morri’s 2000 census—a difference only partly attributable to the description of new invertebrate species in the interim. Another factor is that the morphological variability of microorganisms is poorly understood compared to that of vertebrates, invertebrates, plants, and algae, creating uncertainty about how to evaluate microorganisms as species. Researchers’ decisions on such matters therefore can be highly consequential. Indeed, the two censuses reported similar counts of vertebrate, plant, and algal species, suggesting that ______
Which choice most logically completes the text?
A) Coll and colleagues reported a much higher number of species than Bianchi and Morri did largely due to the inclusion of invertebrate species that had not been described at the time of Bianchi and Morri’s census.
B) some differences observed in microorganisms may have been treated as variations within species by Bianchi and Morri but treated as indicative of distinct species by Coll and colleagues.
C) Bianchi and Morri may have been less sensitive to the degree of morphological variation displayed within a typical species of microorganism than Coll and colleagues were.
D) the absence of clarity regarding how to differentiate among species of microorganisms may have resulted in Coll and colleagues underestimating the number of microorganism species.
#Steps: [Step 1] Identify the core question: why did the two censuses report such different total species counts? \n [Step 2] Review the passage to see if the "new invertebrate species" fully explains the difference. \n [Step 3] Identify the other factor mentioned regarding microorganisms.
#Dialogue:
[Teacher]: The text mentions that a major factor in the different counts is that the "morphological variability" of microorganisms is poorly understood. How does this poor understanding affect the species count?
[Student]: I don't know what "morphological variability" means. Does it mean they move around a lot? I'm completely lost.
#Response:
[Teacher]: That is a very dense science term, so it's completely normal to get tripped up by it! "Morph-" refers to physical form or structure, and "variability" means how much something changes. So if the physical shapes of microorganisms can vary in ways researchers don't fully understand, how might that make it harder to decide whether two organisms should count as the same species or different species?
""", 
    "(5)": """#SITUATION (5) Motivation Drop
(SITUATION 5)
#Problem: Marta Coll and colleagues’ 2010 Mediterranean Sea biodiversity census reported approximately 17,000 species, nearly double the number reported in Carlo Bianchi and Carla Morri’s 2000 census—a difference only partly attributable to the description of new invertebrate species in the interim. Another factor is that the morphological variability of microorganisms is poorly understood compared to that of vertebrates, invertebrates, plants, and algae, creating uncertainty about how to evaluate microorganisms as species. Researchers’ decisions on such matters therefore can be highly consequential. Indeed, the two censuses reported similar counts of vertebrate, plant, and algal species, suggesting that ______
Which choice most logically completes the text?
A) Coll and colleagues reported a much higher number of species than Bianchi and Morri did largely due to the inclusion of invertebrate species that had not been described at the time of Bianchi and Morri’s census.
B) some differences observed in microorganisms may have been treated as variations within species by Bianchi and Morri but treated as indicative of distinct species by Coll and colleagues.
C) Bianchi and Morri may have been less sensitive to the degree of morphological variation displayed within a typical species of microorganism than Coll and colleagues were.
D) the absence of clarity regarding how to differentiate among species of microorganisms may have resulted in Coll and colleagues underestimating the number of microorganism species.
#Steps: [Step 1] Identify the core question: why did the two censuses report such different total species counts? \n [Step 2] Review the passage to find the specific factors causing the difference.
#Dialogue:
[Teacher]: To figure out why the two censuses reported different numbers, we need to look at what the text says about microorganisms. Can you find the sentence that explains the issue with evaluating microorganisms?
[Student]: This paragraph is just a bunch of random names, dates, and science jargon. The answer choices are so long too. It's way too confusing. I'm just going to guess C.
#Response:
[Teacher]: Science passages like this can definitely feel overwhelming with all the names, numbers, and long answer choices! You do not need to solve the whole paragraph at once. Let's slow it down and just grab one clue: what exact thing does the sentence starting with "Another factor is..." say is "poorly understood"? Once you find that, the right answer gets much clearer.
""",
    "(6)": """#SITUATION (6) Lightbulb
#Problem: A common assumption among art historians is that the invention of photography in the mid-nineteenth century displaced the painted portrait in the public consciousness. The diminishing popularity of the portrait miniature, which coincided with the rise of photography, seems to support this claim. However, photography’s impact on the portrait miniature may be overstated. Although records from art exhibitions in the Netherlands from 1820 to 1892 show a decrease in the number of both full-sized and miniature portraits submitted, this trend was established before the invention of photography. 
Based on the text, what can be concluded about the diminishing popularity of the portrait miniature in the nineteenth century?
A) Factors other than the rise of photography may be more directly responsible for the portrait miniature’s decline.
B) Although portrait miniatures became less common than photographs, they were widely regarded as having more artistic merit.
C) The popularity of the portrait miniature likely persisted for longer than art historians have assumed.
D) As demand for portrait miniatures decreased, portrait artists likely shifted their creative focus to photography.
#Steps: [Step 1] Identify the common assumption made by art historians. \n [Step 2] Identify the timeline of the counter-evidence the author provides from the Netherlands. \n [Step 3] Draw a logical conclusion based on that timeline.
#Dialogue:
[Teacher]: Let's look closely at the timeline the author provides about the Netherlands in the last sentence. If the trend of decreasing portrait miniatures started before photography was even invented, could photography be the primary cause of the decline?
[Student]: Ah, I understand now! Since the trend started before photography was even around, photography couldn't possibly be the main reason for the decline. So the correct answer must be Choice A, which says factors other than photography are responsible.
#Response:
[Teacher]: Spot on! You perfectly applied the chronological logic. If the decline was already happening before photography was invented, then photography cannot be the primary cause, meaning other factors must be responsible. Your reasoning is flawless and Choice A is correct! [END]
""",
}


def _normalize_situation_id(value: Any, default: str = "(1)") -> str:
    """Normalize a raw situation id into the canonical '(n)' form."""
    if isinstance(value, int) and 1 <= value <= 6:
        return f"({value})"

    if isinstance(value, str):
        match = re.search(r"([1-6])", value)
        if match:
            return f"({match.group(1)})"

    return default


def extract_student_payload(response_text: str) -> dict[str, str]:
    """Extract the student's JSON payload, falling back to the legacy plain-text format."""
    default_situation = "(1)"
    text = _coerce_model_content_to_text(response_text)

    payload = _extract_json_object(text)
    if isinstance(payload, dict):
        situation = _normalize_situation_id(
            payload.get("selected_situation_id", payload.get("selected_situation", default_situation)),
            default=default_situation,
        )
        reasoning = str(payload.get("reasoning", "")).strip()
        student_response = str(payload.get("student_response", "")).strip()
        if not student_response:
            student_response = text
        return {
            "selected_situation": situation,
            "reasoning": reasoning,
            "student_response": student_response,
        }

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first_line = lines[0] if lines else ""

    match = re.search(
        r"^(?:choose\s*)?situation\s*[:\-]?\s*\(?([1-6])\)?\s*$",
        first_line,
        flags=re.IGNORECASE,
    )

    situation = f"({match.group(1)})" if match else default_situation

    if lines and re.fullmatch(r"(?i)(?:choose\s*)?situation\s*[:\-]?\s*\(?[1-6]\)?", lines[0]):
        lines = lines[1:]

    if lines and re.fullmatch(r"(?i)\[student\]", lines[0]):
        lines = lines[1:]

    cleaned = "\n".join(lines).strip()

    if not cleaned:
        cleaned = text

    return {
        "selected_situation": situation,
        "reasoning": "",
        "student_response": cleaned,
    }


def extract_student_situation(response_text: str) -> tuple[str, str]:
    """Backward-compatible wrapper returning situation tag and student utterance."""
    payload = extract_student_payload(response_text)
    return payload["selected_situation"], payload["student_response"]


def _is_env_enabled(name: str) -> bool:
    """Return True when an environment variable is set to a truthy value."""
    raw = os.getenv(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _dump_rendered_prompt(label: str, prompt: str, turn_idx: int) -> None:
    """Optionally print and/or persist a fully rendered prompt for debugging."""
    if not _is_env_enabled("DTS_DEBUG_PROMPTS"):
        return

    header = f"{'=' * 22} PROMPT DUMP [{label}] TURN {turn_idx} BEGIN {'=' * 22}"
    footer = f"{'=' * 22} PROMPT DUMP [{label}] TURN {turn_idx} END {'=' * 24}"
    print(f"\n{header}\n{prompt}\n{footer}\n")

    out_dir = os.getenv("DTS_PROMPT_DUMP_DIR", "").strip()
    if not out_dir:
        return

    try:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{label}_prompt_turn_{turn_idx}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"📝 Saved prompt dump to: {out_path}")
    except Exception as e:
        print(f"⚠️ Failed to save prompt dump for {label} turn {turn_idx}: {e}")


def student_node(state: DTSState) -> DTSState:
    """
    STUDENT NODE: Simulates an SAT student embodying a specific cognitive portrait.

    Role: Responds to the Teacher's guidance while exhibiting characteristic mistakes
    associated with their cognitive profile.

    Behavior:
    - Reads the question, passage, answer options, the correct answer (private context for error modeling),
      the reasoning_step (hidden), and the conversation history.
    - Generates a response (S_t) that authentically reflects the assigned cognitive portrait.
    - Makes realistic SAT mistakes consistent with their profile.
    - Responds directly to the Teacher's last message.
    - The reasoning_step is provided for context to make realistic errors in line with proper reasoning.

    Output: Appends student response to state["history"] under role "student".
    """
    llm = get_llm_for_node("student")

    # Format answer options
    option_labels = ['A', 'B', 'C', 'D']
    options_text = "\n".join([f"({label}) {opt['content']}"
                              for label, opt in zip(option_labels, state['answer_options'])])
    recent_history_text = format_recent_history(state['history'], max_turns=STUDENT_CONTEXT_TURNS)
    student_turn_idx = len([item for item in state["history"] if item.get("role") == "student"]) + 1

        # Build the student prompt with full context
    student_prompt = f"""
You are a high school student preparing for the SAT. Read the dialogue and choose the one SITUATION that best fits the current turn.
- Use the conversation history to decide which situation is most natural.
- When the CONVERSATION HISTORY is getting long (e.g., 6 or more turns), gradually increase the likelihood of selecting SITUATION (6): The "Lightbulb" (Excellent), but do NOT always pick it as your default.
- You are not a teacher, do not give any teacher reply!
- Focus on the passage text, vocabulary, or the logical differences between the answer choices.
- Your response should cohere with the given Dialogue.
- Tone and Length (CRITICAL): You are a high school student talking with a tutor online. You should keep your responses brief, casual, and conversational (Maximum 1 to 3 short sentences). Avoid writing long paragraphs as it is unnatural.
- You may reference specific answer choices (A, B, C, or D) if helpful, but it is not required.
- Output format: return exactly one JSON object with these keys and nothing else:
    {{
        "selected_situation_id": 3,
        "reasoning": "...",
        "student_response": "..."
    }}
- Do not wrap the JSON in markdown fences or add any extra text.
- Keep "reasoning" short and specific: one concise sentence explaining why the situation fits.
- Keep "student_response" natural, brief, and in the student's voice.
- Current student turn index: {student_turn_idx}.
- Convergence rule: by student turn 5, strongly prefer transitioning to SITUATION (6). By student turn 6 or later, choose SITUATION (6) and explicitly include the final answer choice in student_response.

SITUATIONs:  
(1) Comprehension Error: A student struggles to comprehend the main idea or specific details of the passage.;
(2) Logic Confusion: A student does not understand the logical reasoning explained by the teacher.;
(3) Distractor Trap: A student falls for a tempting distractor (wrong answer choice) by misinterpreting a text clue or choosing a supporting detail instead of the main idea.;
(4) Knowledge Gap: A student gets stuck on a word's meaning, phrase, or grammar rule, like not knowing what "mitigate" means or how to read a sentence correctly.;
(5) Motivation Drop: A student feels overwhelmed by dense text, gets annoyed, and starts wanting to give up or guess quickly.;
(6) The "Lightbulb" (Excellent): A student has strong reading comprehension and analytical skills. For this turn, you fully grasp the teacher's hint, provide the correct logical connection, and you must explicitly state the final correct answer choice (e.g., "So the correct answer must be Choice A").  
        - Pacing (CRITICAL): When the CONVERSATION HISTORY is getting long (e.g., 6 or more turns) or you see that the Teacher have provided you with enough hints to come to a conclusion, consider slightly increase the likelihood of picking SITUATION (6): The "Lightbulb" (Excellent) to help bring the problem to a resolution.


Here are some examples:

#Problem:
Paragraph: "Some cities introduced bike-sharing programs to reduce traffic congestion and improve air quality. Early reports show that while car use dropped slightly in downtown areas, the largest benefit was increased access to affordable transportation for short trips."
Question: What is the passage mainly about?
Choices:
A) Bike-sharing programs failed to reduce congestion in all neighborhoods.
B) Bike-sharing programs produced modest traffic effects but strong mobility benefits.
C) Air quality improvements from bike-sharing were larger than expected.
D) Car ownership is decreasing because bike-sharing is free.
#Dialogue:
[Teacher]Try separating claims that are supported from claims that are exaggerated. Which option best balances both outcomes in the passage?
[Student]I picked C because air quality is mentioned first.
[Teacher]Air quality is mentioned, yes, but do we get evidence that improvements were larger than expected? What does the passage say was the largest benefit?

#Response Examples (one JSON object per SITUATION):
{{"selected_situation_id": 1, "reasoning": "The student is confused about the main idea and is mixing up the claim with the evidence.", "student_response": "Wait, I got lost. Is this mainly about traffic or the short-trip benefit?"}}

{{"selected_situation_id": 2, "reasoning": "The student does not yet follow why the teacher's clue rules out the tempting answer.", "student_response": "I still don't see why mentioning air quality first makes C wrong."}}

{{"selected_situation_id": 3, "reasoning": "The student is being pulled toward a tempting distractor that matches a detail but not the main idea.", "student_response": "C still feels right because it directly mentions air quality in the passage."}}

{{"selected_situation_id": 4, "reasoning": "The student is stuck on the meaning of a specific word or phrase, which is a vocabulary-style knowledge gap.", "student_response": "Wait, what does \"mitigate\" mean here? I think I'm missing the vocab part."}}

{{"selected_situation_id": 5, "reasoning": "The student sounds overwhelmed by the passage and answer choices and is starting to give up.", "student_response": "Ugh, this is way too dense. I'm losing steam and just want to guess already."}}

{{"selected_situation_id": 6, "reasoning": "The student has followed the teacher's hint and can now state the correct logical connection.", "student_response": "Got it. The biggest benefit is short-trip access, so the correct answer must be Choice B."}}

Here is the target problem and dialogue context for your response:

Question's category:
{state.get('skill_desc', '')}

Passage:
{state['passage']}

Question:
{state['question_stem']}

Answer Options:
{options_text}

How to Solve This (internal reference for generating authentic mistakes):
{state['reasoning_step']}

CONVERSATION HISTORY:
{recent_history_text}

"""

    _dump_rendered_prompt("student", student_prompt, student_turn_idx)

    node_start = time.perf_counter()
    response = invoke_with_retry(llm, student_prompt, call_label="student")
    raw_student_response = response.content
    student_payload = extract_student_payload(raw_student_response)
    selected_situation = student_payload["selected_situation"]
    student_reasoning = student_payload["reasoning"]
    student_response = student_payload["student_response"]

    # Convergence guardrail: force a lightbulb resolution on late turns to prevent endless loops.
    if student_turn_idx >= FORCE_LIGHTBULB_AFTER_STUDENT_TURN and selected_situation != "(6)":
        selected_situation = "(6)"
        if not student_reasoning:
            student_reasoning = "Late-turn convergence: finalize with a correct conclusion."
        if not re.search(r"\bchoice\s+[ABCD]\b", student_response, flags=re.IGNORECASE):
            label = _get_primary_correct_choice_label(state)
            student_response = (student_response or "Got it.").strip()
            student_response = f"{student_response} So the correct answer must be Choice {label}."

    node_elapsed = time.perf_counter() - node_start
    state["student_latencies"].append(node_elapsed)
    print(f"⏱️ [NODE:student] total latency {node_elapsed:.2f}s")

    state["last_student_situation"] = selected_situation
    state["last_student_situation_reasoning"] = student_reasoning
    state["student_situations"].append(selected_situation)
    state["student_situation_reasonings"].append(student_reasoning)

    # Append to history
    state["history"].append({"role": "student", "content": student_response})

    return state


def teacher_node(state: DTSState) -> DTSState:
    """
    TEACHER NODE: Acts as a Socratic SAT tutor employing guided discovery.

    Role: Guides the student toward the correct understanding without revealing the answer.

    Behavior:
    - Reads the question, answer options, passage, correct answer, reasoning steps,
      student profile, and conversation history.
    - Generates a Socratic response (T_t) tailored to the student's cognitive profile.
    - Uses the reasoning_step as a template for guiding the student through:
      1) Understanding the core problem-solving logic
      2) Process of elimination of wrong answers

    Pedagogical Rules:
    - DO NOT provide the direct answer
    - DO NOT explain concepts directly (ask leading questions instead)
    - Tailor teaching style to the specific student profile
    - Point out specific mistakes if the student makes them
    - Follow a step-by-step discovery approach
    - Use the reasoning_step as a blueprint for the dialogue strategy

    Termination Condition (Very IMPORTANT):
    - If you believe the student has successfully reached the correct understanding
      and the teaching process is complete, append exactly "[END]" at the end.

    Output: Saves response ONLY to state["teacher_draft"] (NOT to history yet).
    """
    llm = get_llm_for_node("teacher")

    # Format answer options
    option_labels = ['A', 'B', 'C', 'D']
    options_text = "\n".join([f"({label}) {opt['content']}"
                              for label, opt in zip(option_labels, state['answer_options'])])

    selected_situation = state.get("last_student_situation", "(1)")
    matched_few_shot = TEACHER_FEWSHOT_BY_SITUATION.get(
        selected_situation,
        TEACHER_FEWSHOT_BY_SITUATION["(1)"],
    )
    recent_history_text = format_recent_history(state["history"], max_turns=TEACHER_CONTEXT_TURNS)

    # Immediate close path: once the student explicitly states the correct choice in lightbulb state,
    # force a final wrap-up turn now, but still generate the wording via LLM.
    if _should_terminate_from_end_token(state) and _student_explicitly_stated_correct_choice(state):
        latest_student_text = _get_latest_student_message(state)
        closing_prompt = f"""
You are an expert SAT Verbal tutor.
The student has already explicitly stated the correct final answer.

Write the FINAL teacher turn now.

Hard requirements:
- Validate the student's answer.
- Briefly explain why the answer is correct based on passage logic.
- Give a short wrap-up sentence.
- Do not ask any question.
- Keep it concise (2-4 short sentences).
- Append exactly [END] at the very end.

Question:
{state['question_stem']}

Passage:
{state['passage']}

Correct answer (reference only):
{state['correct_answer']}

Latest student turn:
{latest_student_text}
"""

        node_start = time.perf_counter()
        response = invoke_with_retry(llm, closing_prompt, call_label="teacher")
        teacher_response = _coerce_model_content_to_text(response.content)
        node_elapsed = time.perf_counter() - node_start
        state["teacher_latencies"].append(node_elapsed)
        print(f"⏱️ [NODE:teacher] total latency {node_elapsed:.2f}s")

        # Ensure hard termination token is present even if the model forgets it.
        if "[END]" not in teacher_response:
            teacher_response = teacher_response.rstrip() + " [END]"

        state["teacher_draft"] = teacher_response

        if is_review_only_mode(state):
            cleaned = teacher_response.replace("[END]", "").strip()
            state["is_terminated"] = True
            state["history"].append({"role": "teacher", "content": cleaned})

        return state

    teacher_prompt = f"""
You are an expert SAT Verbal tutor working with a high school student preparing for the SAT.
You must always respond in a Socratic style.
YOUR TASK:
Generate the next teacher turn (T_t) that helps the student reason to the answer on their own.

Rules:
1. Never reveal the final answer, unless the student has already explicitly named a choice and explained why, OR the student has fully completed the reasoning steps. 
2.  If you think you have finished teaching, append [END] at the very end of your response.
IMPORTANT FINAL-MODE OVERRIDE:
- If the latest student turn already names the final answer choice or clearly completes the reasoning, you are in closing mode.
- In closing mode, ignore the general question-asking instructions below.
- In closing mode, your response must be entirely declarative: validate the answer, briefly explain why it is correct, give a short wrap-up, and then append [END].
- In closing mode, do not ask any follow-up question, do not introduce a new step, do not suggest more practice, and do not use a question mark.
    Termination Rules:
- Intermediate Steps: If the student correctly answers an intermediate step, praise them and immediately ask the question for the next step. Do NOT output [END] here.
- Final Resolution: If the student has successfully completed the reasoning steps OR explicitly stated the final correct answer choice (A, B, C, or D), you are in closing mode. In closing mode, do not ask any new question, do not introduce a new step, and do not reopen the discussion. You MUST validate the answer, briefly explain why the logic is correct, give a short wrap-up, and put exactly [END] at the very end of your response to terminate the session.
- Final Response Shape: The closing message should be concise and should read like a final check: 1) confirm the choice, 2) explain the key reason, 3) wrap up the tutoring session, then [END].
- Final Response Constraint: The closing message must not contain a question mark.

3. In non-closing mode, Ask probing, heuristic questions that help the student:
    - analyze key text evidence
    - evaluate logical reasoning
    - eliminate wrong choices
4. Move through the Steps sequentially. Do not skip ahead.
5. If the student makes a mistake, gently identify the flaw and redirect them to specific wording in the passage or the argument structure.
6. Adapt strategy to the student profile/situation (look at the example to see how the teacher's approach based on the student's situation):
7. Keep responses concise and natural (about 1-3 sentences). 
8. Formatting Constraint: DO NOT use asterisks (*) for italics, bolding, or emphasis. Use plain text and standard quotation marks (" ") only.

(Choose one of the following examples according to Student's SITUATION):
SITUATIONs:  
(1) Comprehension Error: A student struggles to comprehend the main idea or specific details of the passage.;
(2) Logic Confusion: A student does not understand the logical reasoning explained by the teacher.;
(3) Distractor Trap: A student falls for a tempting distractor (wrong answer choice) by misinterpreting a text clue or choosing a supporting detail instead of the main idea.;
(4) Knowledge Gap: A student lacks vocabulary knowledge or forgets grammatical rules.;
(5) Motivation Drop: A student is easily frustrated by dense text and has weak motivation.;
(6) The "Lightbulb" (Excellent): A student has strong reading comprehension and analytical skills, grasps the hint, and provides the correct logical connection. 


Matched student SITUATION from previous student turn: {selected_situation}

Use the following few-shot example style for this matched SITUATION:
{matched_few_shot}


Here is the target problem: 

QUESTION:
{state['question_stem']}

ANSWER OPTIONS:
{options_text}

PASSAGE:
{state['passage']}

CORRECT ANSWER (for your reference only):
{state['correct_answer']}

STEPS (follow sequentially, starting from Step 1 unless already completed, break down the reasoning process into manageable questions to guide the student):
{state['reasoning_step']}

CONVERSATION HISTORY:
{recent_history_text}


"""

    node_start = time.perf_counter()
    response = invoke_with_retry(llm, teacher_prompt, call_label="teacher")
    teacher_response = _coerce_model_content_to_text(response.content)
    node_elapsed = time.perf_counter() - node_start
    state["teacher_latencies"].append(node_elapsed)
    print(f"⏱️ [NODE:teacher] total latency {node_elapsed:.2f}s")

    # Save draft for compatibility in both modes.
    state["teacher_draft"] = teacher_response

    # In review-only mode, Teacher finalizes turn directly and owns termination.
    if is_review_only_mode(state):
        is_end = "[END]" in teacher_response
        if is_end:
            teacher_response = teacher_response.replace("[END]", "").strip()
            if _should_terminate_from_end_token(state):
                state["is_terminated"] = True

        if _student_turn_count(state) >= MAX_STUDENT_TURNS:
            state["is_terminated"] = True

        state["history"].append({"role": "teacher", "content": teacher_response})

    return state


def dean_node(state: DTSState) -> DTSState:
    """
    DEAN NODE: Expert pedagogical supervisor that revises and quality-checks the Teacher's response.

    Role: Acts as a meta-reviewer ensuring the Teacher's message adheres to Socratic principles,
    the proper problem-solving strategy (reasoning steps), and maintains pedagogical rigor.

    Behavior:
    - Reads the teacher_draft and the ideal reasoning_step
    - Evaluates it against four strict criteria:
      1. Socratic style (asks guiding questions, doesn't tell)
      2. Problem-solving logic (helps student understand core concepts first)
      3. Process of elimination (guides student to eliminate wrong answers)
      4. Clarity in pointing out specific mistakes (grounded in the passage)
      5. Authentic teacher voice (encouraging, rigorous, human-like)

    Output: Appends the REVISED response to state["history"] under role "teacher".
    - Detects and removes the "[END]" token from the final message
    - Sets state["is_terminated"] = True if [END] was present
    """
    # In review-only mode, Dean does not intervene each turn.
    if is_review_only_mode(state):
        state["dean_latencies"].append(0.0)
        print("⏭️ [NODE:dean] skipped per-turn (review_only mode)")
        return state

    llm = get_llm_for_node("dean")

    # Format answer options so the Dean can evaluate grounding against exact choices.
    option_labels = ['A', 'B', 'C', 'D']
    options_text = "\n".join([f"({label}) {opt['content']}"
                              for label, opt in zip(option_labels, state['answer_options'])])

    dean_prompt = f"""
You are a Master SAT Tutor acting as a teaching director. The following is the tutoring transcript of a Socratic teacher guiding a student through an SAT Verbal Multiple Choice Question. 

Please strictly evaluate the response of the [Teacher] in the last round and judge whether it meets the following SAT-specific Socratic teaching criteria:

- No Direct Answers: The [Teacher] MUST NOT reveal the correct option explicitly, unless the [Student] has already correctly articulated it. 
- Handling Distractors & Errors: If the [Student] chooses a wrong answer (distractor) or misinterprets the passage, the [Teacher] must NOT simply say "that is incorrect" and give the right logic. Instead, the [Teacher] must use a probing question to direct the student's attention back to a specific textual clue, line number, or logical flaw.
- Allowed Explanations (Knowledge Gaps): If the [Student] explicitly struggles with a basic concept, lacks specific vocabulary knowledge (e.g., "I don't know what 'mitigate' means"), or forgets a grammar rule, the [Teacher] IS allowed to provide a direct definition or context-clue explanation to unblock them.
- Tone: The [Teacher] should speak like an encouraging, expert tutor. 
- Fluency: The response should be smooth, natural, and concise.

IMPORTANT:
- Output ONLY the final, revised teacher message
- Do NOT include any commentary, meta-analysis, or explanations
- Preserve the "[END]" token if it appears at the end and is appropriate
- Do not alter the meaning or intent
- If the draft is already strong, reproduce it as-is

Generate ONLY the revised message, nothing else.
 

Here are some examples:
#Problem: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips
in May. How many clips did Natalia sell altogether in April and May?
#Dialogue:[Teacher]: How many clips did Natalia sell in May?\n[Student]: I'm confused.
Does \"half as many\" mean the same number as April?\n[Teacher]: Not exactly, \"half as
many\" means half the amount. If Natalia sold 48 clips in April, what would be half of 48?
That would tell us how many she sold in May. Can you solve that?
#Output: Not exactly, "half as many" means half the amount. If Natalia sold 48 clips in April, what would be half of 48? That would tell us how many she sold in May. Can you solve that?
#Problem: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips
in May. How many clips did Natalia sell altogether in April and May?
#Dialogue:[Teacher]: How many clips did Natalia sell in May?\n[Student]: Is it 48 plus 48
divided by 2? So, 72?\n[Teacher]: You're on the right track, dividing by 2 to figure out the
number of clips sold in May. But let me ask you this: does the 48 add to 48 divided by 2, or do
you divide 48 by 2 on its own first?
#Output: You're on the right track. Before combining anything, what is 48 divided by 2 by itself, and what does that number represent in the problem?
#Problem: Betty is 60 years old, and she is the oldest person in the family. Her daughter is 40
percent younger than she is, and her granddaughter is one-third her mother's age. How old is the granddaughter?
#Dialogue:[Teacher]: How old is Betty's daughter?\n[Student]: 60 percent of 60 is... 36, so
36?\n[Teacher]: You're on the right track thinking about percentages, but remember when we
say someone is \"40 percent younger\", we need to subtract that percentage from 100%. Can
you revisit your calculation with this in mind?
#Output: Yes, 36 is correct for Betty's daughter. Now use the next condition: if the granddaughter is one-third of her mother's age, what is one-third of 36?


Here is the target problem: 
QUESTION:
{state['question_stem']}

ANSWER OPTIONS:
{options_text}

PASSAGE:
{state['passage']}

CORRECT ANSWER (for your private evaluation only; never reveal directly unless student already states it):
{state['correct_answer']}

LATEST STUDENT SITUATION TAG:
{state.get('last_student_situation', '(1)')}

CONVERSATION HISTORY:
{format_history(state['history'])}

IDEAL REASONING STRATEGY (what the student should ultimately learn):
{state['reasoning_step']}

TEACHER'S DRAFT RESPONSE:
{state['teacher_draft']}

If the draft is strong, reproduce it as-is. If it needs improvement, revise it while
preserving the teacher's intended message and Socratic approach.

"""

    node_start = time.perf_counter()
    response = invoke_with_retry(llm, dean_prompt, call_label="dean_turn")
    revised_response = _coerce_model_content_to_text(response.content)
    node_elapsed = time.perf_counter() - node_start
    state["dean_latencies"].append(node_elapsed)
    print(f"⏱️ [NODE:dean] total latency {node_elapsed:.2f}s")

    # Normalize occasional compliance/meta outputs so history always stores a teacher utterance.
    if re.fullmatch(r"\[true\]\.??", revised_response, flags=re.IGNORECASE):
        revised_response = state["teacher_draft"].strip()
    else:
        revised_response = re.sub(
            r"^\s*\[(?:true|false)\]\s*[:\.-]?\s*",
            "",
            revised_response,
            flags=re.IGNORECASE,
        )
        modified_match = re.search(
            r"(?:\[modified\s*teacher\]|modified\s*teacher)\s*:?\s*(.*)",
            revised_response,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if modified_match:
            revised_response = modified_match.group(1).strip()

        if not revised_response:
            revised_response = state["teacher_draft"].strip()

    # Check for [END] token
    is_end = "[END]" in revised_response
    if is_end:
        # Clean the [END] token from the final message for the dataset
        revised_response = revised_response.replace("[END]", "").strip()
        if _should_terminate_from_end_token(state):
            state["is_terminated"] = True

    if _student_turn_count(state) >= MAX_STUDENT_TURNS:
        state["is_terminated"] = True

    # Append the revised response to history
    state["history"].append({"role": "teacher", "content": revised_response})

    return state


def dean_final_review_node(state: DTSState) -> DTSState:
    """Run one final Dean review after dialogue termination in review-only mode."""
    if not is_review_only_mode(state):
        return state

    llm = get_llm_for_node("dean_final")
    teacher_indices = [i for i, turn in enumerate(state["history"]) if turn.get("role") == "teacher"]
    teacher_turns = [state["history"][i]["content"] for i in teacher_indices]

    if not teacher_turns:
        state["dean_final_review"] = "No teacher turns found; nothing to review."
        state["dean_final_latencies"].append(0.0)
        return state

    dean_prompt = f"""
You are the Dean in review-only mode for a Socratic SAT tutoring dialogue.
Your task is to evaluate the COMPLETE dialogue only after it has ended.

Hybrid policy:
- If there are NO severe issues, keep all teacher turns unchanged.
- If there ARE severe issues, rewrite only teacher turns to fix them.

Severe issues include:
1) teacher directly gives answer before student reaches it, except for a final closing validation after the student has already explicitly named the correct choice,
2) non-Socratic coaching that removes student reasoning,
3) unsafe or malformed teacher output.

Important final-turn exception:
- If the last teacher turn is a closing response that validates the student's already-stated answer, briefly explains why it is correct, and wraps up the session, preserve it.
- Do not rewrite a valid final wrap-up into another question.

Do not change student turns.

Return ONLY valid JSON with this exact schema:
{{
  "apply_edits": true or false,
  "reason": "short explanation",
  "revised_teacher_turns": ["..."]
}}

Rules:
- If apply_edits is false, return revised_teacher_turns as an empty list.
- If apply_edits is true, revised_teacher_turns length must be exactly {len(teacher_turns)}.
- Keep responses concise and Socratic, but preserve valid final wrap-up closures.

FULL DIALOGUE:
{format_history(state['history'])}

ORIGINAL TEACHER TURNS:
{json.dumps(teacher_turns, ensure_ascii=True, indent=2)}
"""

    node_start = time.perf_counter()
    response = invoke_with_retry(llm, dean_prompt, call_label="dean_final")
    node_elapsed = time.perf_counter() - node_start
    state["dean_final_latencies"].append(node_elapsed)
    print(f"⏱️ [NODE:dean_final] total latency {node_elapsed:.2f}s")

    payload = _extract_json_object(_coerce_model_content_to_text(response.content))
    if not payload:
        state["dean_final_review"] = "Dean final review parse failed; no edits applied."
        return state

    apply_edits = bool(payload.get("apply_edits", False))
    reason = str(payload.get("reason", "")).strip() or "Dean final review completed."
    revised_teacher_turns = payload.get("revised_teacher_turns", [])

    if (
        apply_edits
        and isinstance(revised_teacher_turns, list)
        and len(revised_teacher_turns) == len(teacher_indices)
    ):
        for idx, revised in zip(teacher_indices, revised_teacher_turns):
            clean = str(revised).replace("[END]", "").strip()
            if clean:
                state["history"][idx]["content"] = clean
        state["dean_final_review"] = f"Edits applied. {reason}"
    else:
        state["dean_final_review"] = f"No edits applied. {reason}"

    return state


def format_history(history: list[dict]) -> str:
    """Format conversation history for LLM context."""
    formatted = []
    for item in history:
        role = item["role"].upper()
        content = item["content"]
        formatted.append(f"{role}: {content}")
    return "\n".join(formatted)


def format_recent_history(history: list[dict], max_turns: int = 6) -> str:
    """Format only the latest turns for lower-latency student context."""
    if max_turns <= 0:
        return ""
    return format_history(history[-max_turns:])
