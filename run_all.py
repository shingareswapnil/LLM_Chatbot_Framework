"""
run_all.py
Single entry point — runs the full pipeline end to end.

By default uses 5 static questions from data/static_questions.json
and runs: chatbot → validate → report  (no LLM question generation).

Usage:
  python run_all.py                          # static questions (default)
  python run_all.py --generate               # generate questions with LLM first
  python run_all.py --from validate          # re-validate only
  python run_all.py --only report            # only regenerate report
  python run_all.py --chatbot-mode mock      # use mock chatbot (no real bot needed)
"""

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from datetime import datetime

STEPS = ["generate", "chatbot", "validate", "report"]

STEP_MODULES = {
    "generate": "generate_questions",
    "chatbot":  "run_chatbot",
    "validate": "validate_answers",
    "report":   "report",
}

STEP_MODULES_MULTI = {
    **STEP_MODULES,
    "chatbot": "run_multi_provider",   # uses static questions + all providers
}


def run_step(name: str, modules: dict = None):
    module_name = (modules or STEP_MODULES)[name]
    labels = {
        "generate": "Generating questions",
        "chatbot":  "Running chatbot",
        "validate": "Validating answers",
        "report":   "Building report",
    }
    print(f"\n{'='*60}")
    print(f"  STEP: {labels[name]}")
    print(f"{'='*60}")

    start = time.time()
    mod   = importlib.import_module(module_name)
    mod.main()
    elapsed = time.time() - start
    print(f"\n  ⏱  Done in {elapsed:.1f}s")


def parse_args():
    parser = argparse.ArgumentParser(description="Chatbot Test Automation Pipeline")
    parser.add_argument(
        "--from", dest="from_step", metavar="STEP",
        choices=STEPS,
        help="Start pipeline from this step (skips earlier steps)"
    )
    parser.add_argument(
        "--only", dest="only_step", metavar="STEP",
        choices=STEPS,
        help="Run only this one step"
    )
    parser.add_argument(
        "--chatbot-mode", dest="chatbot_mode",
        choices=["api", "browser", "mock"],
        default=None,
        help="Override chatbot mode (api / browser / mock)"
    )
    parser.add_argument(
        "--generate", dest="generate",
        action="store_true",
        help="Generate questions with LLM instead of using static questions"
    )
    parser.add_argument(
        "--max-questions", dest="max_questions",
        type=int, default=None,
        help="Max questions to generate (0 = unlimited, default: 5)"
    )
    parser.add_argument(
        "--fresh-session", dest="fresh_session",
        choices=["true", "false"], default=None,
        help="Start a fresh chatbot session per question (default: true)"
    )
    parser.add_argument(
        "--multi-provider", dest="multi_provider",
        metavar="PROVIDERS",
        nargs="?",
        const="",           # flag present but no value → read from .env
        default=None,
        help=(
            "Use static questions and test against multiple providers. "
            "Pass a comma-separated list (e.g. openai,kimi,deepseek) or "
            "omit the value to read CHATBOT_PROVIDERS from .env. "
            "Automatically skips the 'generate' step."
        ),
    )
    return parser.parse_args()


STATIC_QUESTIONS_PATH  = "data/static_questions.json"
GENERATED_QUESTIONS_PATH = "data/generated_questions.json"


def use_static_questions():
    """Copy static_questions.json → generated_questions.json so the rest of the pipeline works unchanged."""
    with open(STATIC_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    with open(GENERATED_QUESTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    print(f"  Using {len(questions)} static questions from {STATIC_QUESTIONS_PATH}")


def main():
    args = parse_args()

    # Multi-provider mode
    active_modules = STEP_MODULES
    if args.multi_provider is not None:
        active_modules = STEP_MODULES_MULTI
        # Write providers to env so run_multi_provider.py picks them up
        if args.multi_provider:          # explicit list passed on CLI
            os.environ["CHATBOT_PROVIDERS"] = args.multi_provider
            print(f"⚙️  Multi-provider mode: {args.multi_provider}")
        else:
            existing = os.getenv("CHATBOT_PROVIDERS", os.getenv("LLM_PROVIDER", "openai"))
            print(f"⚙️  Multi-provider mode (from .env): {existing}")
        # Skip question generation — static questions are used
        if not args.from_step and not args.only_step:
            args.from_step = "chatbot"
            print("⚙️  Skipping 'generate' step (static questions)")

    # Override chatbot mode if specified
    if args.chatbot_mode:
        os.environ["CHATBOT_MODE"] = args.chatbot_mode
        print(f"⚙️  Chatbot mode set to: {args.chatbot_mode}")

    if args.max_questions is not None:
        os.environ["MAX_QUESTIONS"] = str(args.max_questions)
        label = "unlimited" if args.max_questions == 0 else str(args.max_questions)
        print(f"⚙️  Max questions set to: {label}")

    if args.fresh_session is not None:
        os.environ["CHATBOT_FRESH_SESSION"] = args.fresh_session
        print(f"⚙️  Fresh session per question: {args.fresh_session}")

    # Determine which steps to run
    if args.only_step:
        steps_to_run = [args.only_step]
    elif args.from_step:
        idx          = STEPS.index(args.from_step)
        steps_to_run = STEPS[idx:]
    elif args.generate:
        steps_to_run = STEPS   # full pipeline including LLM question generation
    else:
        # Default: skip generate, use static questions
        steps_to_run = [s for s in STEPS if s != "generate"]
        use_static_questions()

    print(f"\n🚀 Chatbot Test Pipeline — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Steps to run: {' → '.join(steps_to_run)}")

    pipeline_start = time.time()
    failed_step    = None

    for step in steps_to_run:
        try:
            run_step(step, active_modules)
        except FileNotFoundError as e:
            print(f"\n❌ File not found: {e}")
            print(f"   Hint: make sure previous steps have run first.")
            failed_step = step
            break
        except Exception as e:
            print(f"\n❌ Step '{step}' failed: {e}")
            failed_step = step
            break

    total_time = time.time() - pipeline_start

    print(f"\n{'='*60}")
    if failed_step:
        print(f"  PIPELINE FAILED at step: {failed_step}")
        print(f"  Total time: {total_time:.1f}s")
        sys.exit(1)
    else:
        print(f"  PIPELINE COMPLETE ✅")
        print(f"  Total time: {total_time:.1f}s")
        print(f"  Report: reports/report.html")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
