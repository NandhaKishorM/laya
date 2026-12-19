package agent_test

import (
	"reflect"
	"testing"

	"github.com/NandhaKishorM/laya/laya-go/agent"
)

// bucketHint is the fixed tail of laya.common.warn_unreachable_temperature_buckets.
const bucketHint = "A bucket is '<choice|score|noul>:<2|3-5|6-10|11+>' (see common.temp_bucket)."

// The expected texts are what laya.common.warn_unreachable_temperature_buckets and the ONNXAgent
// paths warn with for the same inputs, read from Python on 4f71f1ce; the checkpoint clamp line
// drops the "laya ONNX: " prefix as the other Go parity tests do. Python names the unreachable
// keys before the clamp line, because an entry under a bucket no question asks for is never read
// whatever its value.
func TestUnreachableTemperatureBucketWarningsMatchPython(t *testing.T) {
	t.Run("checkpoint table", func(t *testing.T) {
		cfg, err := agent.LoadConfig(toyCheckpoint(
			`{"temperature": [1, 7, 1], "temperature_by_options": {"choise:3-5": 99, "": 2, "choice:2": 1.5}}`))
		if err != nil {
			t.Fatal(err)
		}
		want := []string{
			"laya: this checkpoint has temperature_by_options key(s) no question can ask for: '', 'choise:3-5'; these entries never apply. " + bucketHint,
			"this checkpoint ships temperatures outside [0.5, 5] which would distort confidence; clamping choise:3-5=99 -> 5, temperature[1]=7 -> 5. Treat confidence from the affected buckets as uncalibrated.",
		}
		if !reflect.DeepEqual(cfg.Warnings, want) {
			t.Fatalf("warnings = %q\nwant       %q", cfg.Warnings, want)
		}
	})

	t.Run("language override table", func(t *testing.T) {
		a, err := agent.Open(toyCheckpoint(`{}`), &fakeSession{}, agent.WithLangTemperatures(map[string]map[string]any{
			"de": {"temperature_by_options": map[string]any{"bogus": 2, "choice:2": 1.5}},
		}))
		if err != nil {
			t.Fatal(err)
		}
		defer a.Close()
		want := []string{
			"laya: language override 'de' has temperature_by_options key(s) no question can ask for: 'bogus'; these entries never apply. " + bucketHint,
		}
		if got := a.Config().Warnings; !reflect.DeepEqual(got, want) {
			t.Fatalf("warnings = %q\nwant       %q", got, want)
		}
	})

	t.Run("language overrides are reported in sorted raw-tag order", func(t *testing.T) {
		a, err := agent.Open(toyCheckpoint(`{}`), &fakeSession{}, agent.WithLangTemperatures(map[string]map[string]any{
			"pt-BR": {"temperature_by_options": map[string]any{"z": 2, "a": 3}},
			"de":    {"temperature_by_options": map[string]any{"bogus": 2}},
		}))
		if err != nil {
			t.Fatal(err)
		}
		defer a.Close()
		want := []string{
			"laya: language override 'de' has temperature_by_options key(s) no question can ask for: 'bogus'; these entries never apply. " + bucketHint,
			"laya: language override 'pt-BR' has temperature_by_options key(s) no question can ask for: 'a', 'z'; these entries never apply. " + bucketHint,
		}
		if got := a.Config().Warnings; !reflect.DeepEqual(got, want) {
			t.Fatalf("warnings = %q\nwant       %q", got, want)
		}
	})

	t.Run("calibration table", func(t *testing.T) {
		a, err := agent.Open(toyCheckpoint(`{"max_len": 128}`), &fakeSession{}, agent.WithCalibration([]byte(
			`{"version": 1, "temperature": [1, 1, 1], "temperature_by_options": {"choice:2": 1.0, "x": 6}}`)))
		if err != nil {
			t.Fatal(err)
		}
		defer a.Close()
		want := []string{
			"laya: this calibration JSON has temperature_by_options key(s) no question can ask for: 'x'; these entries never apply. " + bucketHint,
			"laya: calibration temperatures are invalid or outside [0.5, 5]; using x=6 -> 5. Treat confidence from the affected entries as uncalibrated.",
		}
		if got := a.Config().Warnings; !reflect.DeepEqual(got, want) {
			t.Fatalf("warnings = %q\nwant       %q", got, want)
		}
	})

	// ONNXAgent.__init__ emits in this order: checkpoint names, language overrides, checkpoint
	// clamp, then calibration (identity first, then names, then clamp).
	t.Run("checkpoint, language and calibration order", func(t *testing.T) {
		a, err := agent.Open(
			toyCheckpoint(`{"max_len": 128, "head_max_len": 64, "temperature": [1, 7, 1], "temperature_by_options": {"choise:3-5": 99, "choice:2": 1.5}}`),
			&fakeSession{},
			agent.WithLangTemperatures(map[string]map[string]any{
				"de": {"temperature_by_options": map[string]any{"bogus": 2, "choice:2": 1.5}},
			}),
			agent.WithCalibration([]byte(`{"version": 1, "temperature": [1, 1, 1], "temperature_by_options": {"choice:2": 1.0, "x": 6}}`)),
		)
		if err != nil {
			t.Fatal(err)
		}
		defer a.Close()
		want := []string{
			"laya: this checkpoint has temperature_by_options key(s) no question can ask for: 'choise:3-5'; these entries never apply. " + bucketHint,
			"laya: language override 'de' has temperature_by_options key(s) no question can ask for: 'bogus'; these entries never apply. " + bucketHint,
			"this checkpoint ships temperatures outside [0.5, 5] which would distort confidence; clamping choise:3-5=99 -> 5, temperature[1]=7 -> 5. Treat confidence from the affected buckets as uncalibrated.",
			"laya: this calibration JSON has temperature_by_options key(s) no question can ask for: 'x'; these entries never apply. " + bucketHint,
			"laya: calibration temperatures are invalid or outside [0.5, 5]; using x=6 -> 5. Treat confidence from the affected entries as uncalibrated.",
		}
		if got := a.Config().Warnings; !reflect.DeepEqual(got, want) {
			t.Fatalf("warnings = %q\nwant       %q", got, want)
		}
	})

	t.Run("all twelve reachable buckets are quiet", func(t *testing.T) {
		cfg, err := agent.LoadConfig(toyCheckpoint(`{"temperature_by_options": {
			"choice:2": 1, "choice:3-5": 1, "choice:6-10": 1, "choice:11+": 1,
			"score:2": 1, "score:3-5": 1, "score:6-10": 1, "score:11+": 1,
			"noul:2": 1, "noul:3-5": 1, "noul:6-10": 1, "noul:11+": 1}}`))
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.Warnings) != 0 {
			t.Errorf("warnings = %q, want none", cfg.Warnings)
		}
	})
}
