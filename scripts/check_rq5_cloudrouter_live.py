"""Run a single capped synthetic completion on each authorized CloudRouter route."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts.prepare_rq5_cloudrouter_tranche import PREPARATION, read, write_new
from scripts.rq5_cloudrouter_budget import BudgetStop
from scripts.rq5_cloudrouter_wire import ROUTES

CHECK_CLAIM = wiring.STATE / "live_transport_claim.json"
PROMPT = 'Return exactly this JSON object without Markdown or commentary: {"ready":true}'


def run(expected_plan_sha: str) -> dict:
    selection, authorization, authorization_sha = wiring.load_authorized_scope()
    plan, plan_sha = read(PREPARATION / "dry_plan.json")
    if (
        plan_sha != expected_plan_sha or authorization.get("prepared_plan_sha256") != plan_sha
        or plan.get("status") != "DRY_PLAN_ONLY"
        or plan.get("selection_sha256") != authorization["selection_sha256"]
        or len(plan["cells"]) != selection["cell_count"]
    ):
        raise BudgetStop("The prepared tranche plan does not match the live check scope")
    if wiring.LIVE_CHECK.exists() or CHECK_CLAIM.exists():
        raise BudgetStop("A live transport check already started. Preserve the existing receipts.")
    keys = {model: wiring.group_key(model) for model in ROUTES}
    budget = wiring.open_budget(selection, authorization, authorization_sha)
    max_exposure = max(
        rate.upper_charge(rate.prompt_token_limit, 1024) for rate in budget.rates.values()
    )
    if budget.prior + max_exposure > budget.cap:
        raise BudgetStop("A synthetic reservation cannot fit under the cap")
    write_new(CHECK_CLAIM, {
        "authorization_sha256": authorization_sha, "dry_plan_sha256": plan_sha,
        "started_at_utc": datetime.now(UTC).isoformat(), "maximum_completion_requests": 4,
        "study_cells_attempted": 0,
    })
    rows = []
    with wiring.provider_client(60) as client:
        for model, (path, field) in ROUTES.items():
            response = budget.complete(
                client, {field: keys[model]}, f"cloudrouter-live-check-{model}", model,
                [{"role": "user", "content": PROMPT}], 0.0, 1024,
            )
            choice = response["choices"][0]
            try:
                decoded = json.loads(choice["message"]["content"])
            except ValueError:
                decoded = None
            if (
                choice["finish_reason"] != "stop" or not isinstance(decoded, dict)
                or set(decoded) != {"ready"} or decoded["ready"] is not True
            ):
                raise BudgetStop("The exact model returned an unusable live-check reply")
            rows.append({"model": model, "path": path, "usage": response["usage"]})
    result = {
        "status": "PASS", "finished_at_utc": datetime.now(UTC).isoformat(),
        "authorization_sha256": authorization_sha, "dry_plan_sha256": plan_sha,
        "routes": rows, "study_cells_attempted": 0,
    }
    write_new(wiring.LIVE_CHECK, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-plan-sha256")
    args = parser.parse_args()
    if args.execute_plan_sha256 is None:
        print(json.dumps({
            "authorization_present": wiring.AUTHORIZATION.is_file(),
            "live_check_receipt_present": wiring.LIVE_CHECK.is_file(),
            "study_calls_during_status": 0,
        }))
        return
    try:
        output = run(args.execute_plan_sha256)
    except BudgetStop as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps({"status": output["status"], "routes": len(output["routes"])}))


if __name__ == "__main__":
    main()
