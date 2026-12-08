"""Terminal mode of the Log Analysis Agent.

Run from the project folder:
    python -m log_agent_app.cli path\\to\\file.log [--model llama3.2:3b] [--no-llm]

Same detector (engine.py) and same grounding rules (narrator.py) as the Streamlit page.
Output is plain ASCII, and control characters from the log or the model are removed so that
a log file cannot drive the terminal with escape sequences.
"""
import argparse
import re
import sys
import textwrap
import threading
from pathlib import Path

from log_agent_app import engine, narrator

HELP = """Commands:
  list              the ranked anomalies again
  show N            evidence for anomaly AN (show 3 = show A3)
  ask QUESTION      ask the local LLM; plain sentences work too (mention an id such as A2)
  summary           what was detected in the file
  help              this text
  quit              leave"""

CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe(text):
    text = CONTROL.sub("", str(text).replace("\t", " ").replace("\r", " "))
    return text.encode("ascii", "replace").decode("ascii")


def out(text="", indent="", width=110):
    """Print untrusted-safe text, wrapped, keeping the line breaks it already has."""
    for line in str(text).split("\n"):
        line = safe(line)
        print(textwrap.fill(line, width=width, initial_indent=indent, subsequent_indent=indent + "  ")
              if line.strip() else "")


def rule(title):
    print(f"\n== {title} " + "=" * max(4, 76 - len(title)))


def summary(result, name):
    info = result["info"]
    rule(f"Detected: {safe(name)}")
    out(f"Format      : {info['format']}")
    out(f"Lines       : {info['lines']:,}   Templates: {info['templates']:,}")
    out(f"Time range  : {info['time_start']} to {info['time_end']}")
    out(f"Components  : {', '.join(f'{k} ({v:,})' for k, v in info['components'][:6])}")
    out(f"Detector    : {result['model']} (method evaluated on the 2,000-line samples only)")
    if "window_lines" in result:
        out(f"Findings    : {len(result['anomalies'])} anomalies "
            f"({result['flagged_windows']} of {result['scored_windows']} windows of "
            f"{result['window_lines']} lines flagged)")
    for note in result["notes"]:
        out(f"NOTE: {note}")


def ranked(result):
    rule("Anomalies, most severe first")
    if not result["anomalies"]:
        print("None flagged.")
        return
    print(f"{'id':<5}{'severity':<10}{'score':>7}  {'lines':<15}{'errors':>6}  main reason")
    for a in result["anomalies"]:
        span = f"{a['first_line']}-{a['last_line']}"
        reason = safe(a["top_features"][0]["meaning"])[:60]
        print(f"{a['id']:<5}{a['severity']:<10}{a['score']:>7.3f}  {span:<15}{a['error_lines']:>6}  {reason}")
    print("Ids are numbered in line order. Type 'show N' for the evidence.")


def show(a):
    rule(f"{a['id']}  {a['severity']}  lines {a['first_line']}-{a['last_line']}")
    out(f"{a['ts_start']} to {a['ts_end']}  |  score {a['score']:.3f} (threshold {a['threshold']:.3f})  |  "
        f"{a['error_lines']} error and {a['warning_lines']} warning lines")
    out(a["summary"])
    print("\nWhy the model flagged it (SHAP: positive pushes towards anomalous; z: distance from usual)")
    print(f"  {'SHAP':>7}{'z':>8}{'value':>10}{'usual':>10}  measure")
    for f in a["top_features"]:
        print(f"  {f['shap']:>+7.3f}{f['z']:>+8.1f}{f['value']:>10.3g}{f['baseline_mean']:>10.3g}  "
              f"{safe(f['meaning'])[:68]}")
    print("\nEvidence lines")
    for e in a["evidence"]:
        out(f"{e['event_id']} x{e['count_in_window']}  {e['level']}  {e['status']}", "  ")
        for x in e["examples"]:
            out(f"L{x['line_id']}: {x['raw_line']}", "    ")
    before = a["before"]
    print(f"\nIn the {before['lines_looked_at']} lines before ({before['warning_or_error_lines']} warning/error)")
    for e in before["events"]:
        out(f"L{e['line']} x{e['count']}: {e['raw_line']}", "  ")


def answer(result, question, model):
    if model:
        print(f"({model} is writing; this can take a minute on this CPU)", flush=True)
        reply = narrator.ask(result, question, model)
    else:
        focus = narrator.focus_for(result, question)
        reply = {"text": narrator.fallback(focus) or "The detector flagged nothing in this file.",
                 "source": "template", "reason": "LLM not in use", "ids": set(), "lines": set()}
    print()
    out(reply["text"])
    if reply["source"] == "template":
        out(f"-- Template summaries shown ({reply['reason']}).")
        return
    out(f"-- Written by {reply['source']}. Checked: the cited ids and line numbers exist in the findings. "
        "The wording itself is not fact-checked.")
    texts = {}
    for a in result["anomalies"]:
        for e in a["evidence"]:
            texts.update((x["line_id"], x["raw_line"]) for x in e["examples"])
        texts.update((e["line"], e["raw_line"]) for e in a["before"]["events"])
    cited = [n for n in sorted(reply["lines"]) if n in texts]
    if cited:
        print("-- Cited lines:")
        for n in cited:
            out(f"L{n}: {texts[n]}", "   ")


def handle(line, result, name, model):
    """Run one command. Returns False when the user wants to leave."""
    line = line.lstrip("\ufeff")                 # PowerShell adds one when input is piped
    word, _, rest = line.strip().partition(" ")
    command, rest = word.lower(), rest.strip()
    if command in ("quit", "exit", "q"):
        return False
    if command in ("help", "?"):
        print(HELP)
    elif command == "list":
        ranked(result)
    elif command == "summary":
        summary(result, name)
    elif command == "show":
        wanted = "A" + rest.upper().lstrip("A")
        found = next((a for a in result["anomalies"] if a["id"] == wanted), None)
        if found:
            show(found)
        else:
            out(f"No anomaly '{rest}'. Type 'list' to see the ids.")
    elif command == "ask" and not rest:
        print("Usage: ask QUESTION, for example: ask why was A1 flagged?")
    elif command == "ask":
        answer(result, rest, model)
    elif rest:                      # a sentence: treat it as a question
        answer(result, line.strip(), model)
    elif command:
        out(f"Unknown command '{word}'. Type 'help'.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m log_agent_app.cli", description="Analyse a log file in the terminal.")
    p.add_argument("logfile", type=Path)
    p.add_argument("--model", help="Ollama model for answers (default: the fastest one installed)")
    p.add_argument("--no-llm", action="store_true", help="template summaries only")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    if not args.logfile.is_file():
        out(f"No such file: {args.logfile}")
        return 2
    print("Parsing and running the detector...", flush=True)
    try:
        result = engine.analyse(args.logfile.read_text(encoding="utf-8", errors="replace"))
    except (ValueError, OSError) as error:
        out(f"Could not analyse the file: {error}")
        return 1
    name = args.logfile.name
    summary(result, name)
    ranked(result)

    models = [] if args.no_llm else narrator.available()
    if args.model and args.model not in models and not args.no_llm:
        out(f"Model '{args.model}' is not one of the installed narrator models: {', '.join(models) or 'none'}")
    model = args.model if args.model in models else (models[-1] if models else None)
    if model:
        threading.Thread(target=narrator.warm_up, args=(model,), daemon=True).start()
    elif not args.no_llm:
        out(narrator.OLLAMA_HELP)
    out(f"\nChat: {model or 'no LLM, template summaries only'}. Type 'help' for commands.")
    while True:
        try:
            line = input("\nagent> ")
            if not handle(line, result, name, model):
                break
        except (EOFError, KeyboardInterrupt):
            print()
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
