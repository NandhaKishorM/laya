import { applyConfidenceGate, GATE_STATES } from "../../src/index.js";
import type { GateState, RoutedResult, SystemOneResult } from "../../src/index.js";

declare const one: SystemOneResult;
declare const routed: RoutedResult[];

// The gate takes the results the SDK returns, as Python's takes its dicts, and an omitted
// threshold is the ungated call.
applyConfidenceGate(one);
applyConfidenceGate(one, 0.8);
applyConfidenceGate(routed, { "choice:2": 0.9, default: 0.5 });

const state: GateState | undefined = one.answers.q?.abstention;
const threshold: number | undefined = one.answers.q?.abstention_threshold;
export const states: readonly GateState[] = GATE_STATES;
void state;
void threshold;

// @ts-expect-error a state outside GATE_STATES is not one
export const bogus: GateState = "skipped";
