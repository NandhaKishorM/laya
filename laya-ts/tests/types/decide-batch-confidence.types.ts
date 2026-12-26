import { decideBatch } from "../../src/index.js";
import type { Agent, DecideBatchOptions, Router } from "../../src/index.js";

declare const agent: Agent;
declare const router: Router;
const schema = { type: "object", properties: { accepted: { type: "boolean" } } };
const thresholds = { "choice:2": 0.9, default: 0.5 };

export const camel: DecideBatchOptions = { minConfidence: thresholds };
export const snake: DecideBatchOptions = { min_confidence: thresholds };
void decideBatch(agent, ["a"], schema, camel);
void agent.decideBatch(["a"], schema, { min_confidence: thresholds });
void router.decideBatch(["a"], schema, { minConfidence: thresholds, returnDetails: true });

// @ts-expect-error the same bucket names are required for single and batch decisions
export const invalid: DecideBatchOptions = { minConfidence: { "choice:2-5": 0.9 } };
