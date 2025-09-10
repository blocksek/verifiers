import contextlib
import io
import verifiers as vf
from datasets import Dataset


CODE_SNIPPETS = [
    "print('Hello, world!'.upper())",
    "for i in range(3):\n    print(i)",
    "s = 'abc'\nprint(s[::-1])",
]


def _run_snippet(snippet: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(snippet, {})
    return buf.getvalue().strip()


def load_environment() -> vf.Environment:
    """Load a tiny environment that checks Python code output."""
    data = []
    for snippet in CODE_SNIPPETS:
        output = _run_snippet(snippet)
        prompt = (
            "What is the output of the following Python code?\n"
            f"```python\n{snippet}\n```"
        )
        data.append(
            {
                "prompt": [{"role": "user", "content": prompt}],
                "answer": output,
                "task": "basic-code",
            }
        )
    eval_dataset = Dataset.from_list(data)
    parser = vf.Parser()

    def exact_match_reward_func(parser, completion, answer, **kwargs) -> float:
        response = parser.parse_answer(completion) or ""
        return 1.0 if response.strip() == answer else 0.0

    rubric = vf.Rubric(parser=parser, funcs=[exact_match_reward_func])
    return vf.SingleTurnEnv(eval_dataset=eval_dataset, parser=parser, rubric=rubric)
