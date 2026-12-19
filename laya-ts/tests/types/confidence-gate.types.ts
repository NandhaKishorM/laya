import { applyConfidenceGate, GATE_STATES, jevConfidence } from "../../src/index.js";
import type { ChoiceAnswer, GateState, NoulAnswer, RoutedResult, ScoreAnswer, SystemAnswer, SystemOneResult } from "../../src/index.js";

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

declare const choiceAns: ChoiceAnswer;
declare const scoreAns: ScoreAnswer;
declare const noulAns: NoulAnswer;
declare const sysAns: SystemAnswer;
const jevFromChoice: number | null = jevConfidence(choiceAns);
const jevFromScore: number | null = jevConfidence(scoreAns);
const jevFromNoul: number | null = jevConfidence(noulAns);
const jevFromUnion: number | null = jevConfidence(sysAns);
const jevFromRaw: number | null = jevConfidence({ type: "choice", probabilities: { a: 0.9, b: 0.1 } });
void jevFromChoice;
void jevFromScore;
void jevFromNoul;
void jevFromUnion;
void jevFromRaw;

// @ts-expect-error a state outside GATE_STATES is not one
export const bogus: GateState = "skipped";
