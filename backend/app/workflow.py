"""The triage pipeline as an Agno Workflow: five steps, always in the same order.

Why a Workflow and not one agent with tools? A small local model (Mistral 7B)
is not reliable at choosing tools, and triage must be predictable. So the order
is fixed: four fast, deterministic ML steps, then one agent step for the reply.
Each step is a plain function of the previous results: easy to test and debug.
"""
import time

from agno.workflow import Step, Workflow
from agno.workflow.types import StepInput, StepOutput

from .engine import get_engine
from .extract import extract_details
from .reply import draft_reply
from .urgency import score_urgency


def _timed(fn):
    """Wrap a step so its output also says how long it took (shown in the UI)."""
    def step(step_input: StepInput) -> StepOutput:
        start = time.perf_counter()
        content = fn(step_input)
        content["ms"] = round((time.perf_counter() - start) * 1000, 1)
        return StepOutput(content=content)
    step.__name__ = fn.__name__
    return step


def _options(si: StepInput) -> dict:
    return si.additional_data or {}


@_timed
def dettagli(si: StepInput) -> dict:
    return {"valore": extract_details(si.input)}


@_timed
def categoria(si: StepInput) -> dict:
    vector = get_engine().encoder.encode([si.input])[0]
    # The vector travels to step 4 so the text is encoded only once.
    return {"valore": get_engine().category.predict(vector), "vettore": vector}


@_timed
def urgenza(si: StepInput) -> dict:
    return {"valore": score_urgency(si.input)}


@_timed
def duplicati(si: StepInput) -> dict:
    engine = get_engine()
    threshold = _options(si).get("threshold") or engine.threshold
    details = si.get_step_content("dettagli")["valore"]
    vector = si.get_step_content("categoria")["vettore"]
    return {"valore": engine.index.check(si.input, details, vector, threshold)}


@_timed
def risposta(si: StepInput) -> dict:
    if not _options(si).get("with_reply", True):
        return {"valore": None}
    analysis = {name: si.get_step_content(name)["valore"]
                for name in ("dettagli", "categoria", "urgenza", "duplicati")}
    return {"valore": draft_reply(si.input, analysis)}


STEP_NAMES = ["dettagli", "categoria", "urgenza", "duplicati", "risposta"]
triage_workflow = Workflow(
    name="Triage ticket",
    description="Analizza un messaggio di supporto e prepara una bozza di risposta.",
    steps=[Step(name=n, executor=fn) for n, fn in
           zip(STEP_NAMES, [dettagli, categoria, urgenza, duplicati, risposta])],
)


def triage(text: str, with_reply: bool = True, threshold: float | None = None) -> dict:
    run = triage_workflow.run(input=text, additional_data={"with_reply": with_reply, "threshold": threshold})
    steps = {r.step_name: r.content for r in run.step_results}
    missing = [n for n in STEP_NAMES if n not in steps]
    if missing:  # a step raised: Agno stops the run; surface it instead of a KeyError later
        raise RuntimeError(f"workflow stopped before steps {missing}: {run.content}")
    result = {name: steps[name]["valore"] for name in STEP_NAMES}
    result["tempi_ms"] = {name: steps[name]["ms"] for name in STEP_NAMES}
    return result
