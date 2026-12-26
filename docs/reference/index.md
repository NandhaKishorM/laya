# Python API

These pages are generated from the docstrings in `laya/`, so they change with the code. Apart
from `ONNXAgent`, `laya.train` and `laya.common`'s `state_room`, `window_budget` and
`collapsed_options`, every name below can be imported from the top-level package, for example
`from laya import Router`.

- [Agent](agent.md): `Agent` and `load` run one checkpoint; `ONNXAgent` runs an exported ONNX
  model.
- [Router](router.md): `Router` picks the checkpoint for each request; `RouteDecision` records
  the choice.
- [Helpers](helpers.md): language detection, email cleaning, question presets, shortlisting
  and calibration utilities.
- [Shield](../shield.md): `Shield`, `Event` and `Answer`, the firewall for your own site and API; `Event` and
  `Answer` are imported from `laya.shield`.
- [Fine-tuning](train.md): `finetune` and `TrainConfig` from `laya.train`, imported from that
  module rather than the top-level package, and the pieces they are built from.
- [LangChain components](langchain.md): `LayaRouter`, `LayaGuardrail`, `LayaTriage` and
  `LayaEvaluator`.

Prediction hooks have a hand-written [API reference](../hooks/api.md) with the rest of the
[hooks guide](../hooks/index.md).
