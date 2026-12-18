"""Specify a read, render the requested views, and answer with the same VLM."""

import json

from .prompts import text_prompt, visual_prompt


class InvalidReply(ValueError):
    """A malformed model output is scored as an incorrect answer."""


def parse_request(raw, fields):
    try:
        reply = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidReply("invalid JSON") from exc
    if not isinstance(reply, dict) or reply.keys() != fields.keys():
        raise InvalidReply("invalid keys")
    if not all(isinstance(reply[k], t) for k, t in fields.items()):
        raise InvalidReply("invalid field type")
    return reply


def specify(ask, steps):
    if steps == 1:
        return ask("oneshot_prompt", {"answer": str, "to": str, "from": str})

    reply = ask("need_image", {"answer": str, "reason": str})
    if reply["answer"] != "need rendering":
        return reply
    if steps == 2:
        request = ask("how_to_render_and_what", {"to": str, "from": str, "reason": str})
    elif steps == 3:
        mode = ask("which_rendering", {"mode": str, "reason": str})["mode"]
        if mode == "object-specific":
            request = ask("which_object_surround", {"to": (str, list), "reason": str})
            request["from"] = "surround"
        elif mode == "viewpoint-dependent":
            request = ask("which_objects_directional", {"to": str, "from": str, "reason": str})
        else:
            raise InvalidReply("invalid rendering mode")
    else:
        raise ValueError("steps must be 1, 2 or 3")
    return {"answer": "need rendering", "to": request["to"], "from": request["from"]}


def render(scene, request):
    target, source = request["to"], request["from"]
    if source == "surround":
        names = target if isinstance(target, list) else [target]
        if not names or any(not isinstance(n, str) or n not in scene.objects for n in names):
            raise InvalidReply("invalid surround target")
        return "vqa_surround", scene.surround(names)
    if not isinstance(target, str) or target not in scene.objects:
        raise InvalidReply("invalid target")
    if source not in scene.objects:
        raise InvalidReply("invalid source")
    if source == target:
        raise InvalidReply("identical source and target")
    return "vqa_directional", scene.directional(source, target)


def answer(question, scene, agent, steps=1, save_dir=None):
    """Keep raw replies so that rendering requests and format failures can be audited."""
    trace = []

    def ask(template, fields):
        raw = agent(text_prompt(template, question, scene.objects))
        trace.append(raw)
        return parse_request(raw, fields)

    try:
        request = specify(ask, steps)
        prediction = request["answer"]
        if prediction == "need rendering":
            name, views = render(scene, request)
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                for index, image in enumerate(views):
                    image.save(save_dir / f"{index}.png")
            prediction = agent(visual_prompt(name, question, len(views)), images=views)
        return {"prediction": prediction, "specifier_replies": trace, "error": None}
    except InvalidReply as exc:
        return {"prediction": None, "specifier_replies": trace, "error": str(exc)}
