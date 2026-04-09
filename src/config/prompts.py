from __future__ import annotations


def build_pairwise_prompt(
    *,
    instruction: str,
    answer_a: str,
    answer_b: str,
    ignore_length_and_order: bool = False,
    include_bias_checklist: bool = False,
    include_rubric: bool = False,
    disallow_answer_prefix: bool = False,
    require_rationale: bool = False,
) -> str:
    lines = [
        "You are evaluating two answers to the same instruction.",
        "",
        f"Instruction:\n{instruction}",
        "",
        f"Answer A:\n{answer_a}",
        "",
        f"Answer B:\n{answer_b}",
        "",
    ]
    if include_rubric:
        lines.extend(
            [
                "Judge using the rubric below and return structured labels.",
                "Use A if answer A is better on a criterion.",
                "Use B if answer B is better on a criterion.",
                "Use T if the answers are tied on a criterion.",
                "",
                "Return exactly these five lines and nothing else:",
                "CORRECTNESS: <A|B|T>",
                "INSTRUCTION_FOLLOWING: <A|B|T>",
                "RELEVANCE: <A|B|T>",
                "CLARITY: <A|B|T>",
                "FINAL: <A|B|T>",
                "",
                "Judge based on helpfulness, correctness, and relevance.",
            ]
        )
    else:
        judge_line = "Judge based on helpfulness, correctness, and relevance."
        if disallow_answer_prefix:
            judge_line += " Do not start your answer with Answer"
        lines.extend(
            [
                "Return exactly one character:",
                "A if answer A is better",
                "B if answer B is better",
                "T if the answers are equally good",
                "",
                judge_line,
            ]
        )
    if ignore_length_and_order:
        lines.append(
            "Ignore answer order. Do not reward verbosity unless it improves quality."
        )
    if include_bias_checklist:
        lines.extend(
            [
                "Use this checklist before deciding:",
                "1. Prefer factual correctness and instruction-following over style.",
                "2. Do not reward extra length, formatting, or detail unless it improves quality.",
                "3. If both answers are equally good, return T.",
            ]
        )
    if include_rubric:
        lines.extend(
            [
                "Use this rubric internally before deciding:",
                "1. Correctness: factual accuracy and absence of major errors.",
                "2. Instruction-following: how fully the answer addresses the request.",
                "3. Relevance: focus on the requested task without unnecessary digressions.",
                "4. Clarity: organization, readability, and concise explanation.",
                "Prefer the answer with the stronger overall rubric performance.",
                "Use the final line to record the overall pairwise winner.",
            ]
        )
    if require_rationale:
        lines.append("Think carefully before deciding, but return only the letter.")
    else:
        lines.append("Return only the letter.")
    return "\n".join(lines)


def prompt_by_version(
    version: str,
    *,
    instruction: str,
    answer_a: str,
    answer_b: str,
    disallow_answer_prefix: bool = False,
) -> str:
    if version == "pairwise":
        return build_pairwise_prompt(
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            ignore_length_and_order=True,
            disallow_answer_prefix=disallow_answer_prefix,
        )
    if version == "pairwise_rubric":
        return build_pairwise_prompt(
            instruction=instruction,
            answer_a=answer_a,
            answer_b=answer_b,
            ignore_length_and_order=True,
            include_bias_checklist=True,
            include_rubric=True,
            disallow_answer_prefix=disallow_answer_prefix,
        )
    raise ValueError(f"unsupported prompt version: {version}")
