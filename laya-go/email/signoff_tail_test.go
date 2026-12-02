package email

import "testing"

// The mid-body sign-off cases and the boundaries of the guards isSignatureTail applies, taken from
// tests/test_email.py (one value on each side of every constant), so a guard that is loosened,
// tightened or dropped fails here by name.
func TestSignatureTailBoundaries(t *testing.T) {
	for _, c := range []struct{ name, body, want string }{
		{"mid-body thanks-then-second-request",
			"Hi,\nCan you resend my invoice for March?\nThanks!\n\nAlso, my card ending 4242 was charged twice on the 3rd. Please refund one charge urgently.\nOrder #8841.",
			"Hi,\nCan you resend my invoice for March?\nThanks!\n\nAlso, my card ending 4242 was charged twice on the 3rd. Please refund one charge urgently.\nOrder #8841."},
		{"mid-body short-thanks-then-request",
			"Hi team,\nThanks,\nbut my order #123 never arrived and I want a refund today.\nPlease escalate.",
			"Hi team,\nThanks,\nbut my order #123 never arrived and I want a refund today.\nPlease escalate."},
		{"mid-body regards-then-request",
			"Hello\nRegards,\nthe invoice total is wrong: charged 500 instead of 50.\nPlease fix.",
			"Hello\nRegards,\nthe invoice total is wrong: charged 500 instead of 50.\nPlease fix."},
		{"mid-body device-footer-then-request",
			"Hi\nSent from my iPhone\nPlease unlock my account, I cannot log in at all.",
			"Hi\nSent from my iPhone\nPlease unlock my account, I cannot log in at all."},
		{"a short signature block still goes",
			"Please refund order 8841.\nThanks!\nJohn Smith\nACME Ltd",
			"Please refund order 8841."},
		{"a signature followed by a disclaimer still goes",
			"Please refund order 8841.\nRegards,\nJohn\n\nThis email is confidential and intended solely for the addressee.",
			"Please refund order 8841."},
		{"a later signature is found past a mid-body sign-off",
			"Hi,\nThanks!\nAlso please refund order 8841, it was charged twice this week.\nCheers,\nJohn",
			"Hi,\nThanks!\nAlso please refund order 8841, it was charged twice this week."},
		{"boundary tail of 10 short lines is still a signature",
			"Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9",
			"Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19"},
		{"boundary tail of 11 short lines is text",
			"Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9\nA10",
			"Please refund order 8841.\nDetail 1\nDetail 2\nDetail 3\nDetail 4\nDetail 5\nDetail 6\nDetail 7\nDetail 8\nDetail 9\nDetail 10\nDetail 11\nDetail 12\nDetail 13\nDetail 14\nDetail 15\nDetail 16\nDetail 17\nDetail 18\nDetail 19\nThanks!\nA0\nA1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\nA9\nA10"},
		{"boundary a 60-character tail line is still a signature",
			"Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
			"Please refund order 8841."},
		{"boundary a 61-character tail line is text",
			"Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
			"Please refund order 8841.\n--\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"},
		{"boundary mid-body '--' followed by a sentence keeps it",
			"Config issue:\n--\nPlease check the server, it crashes on login.",
			"Config issue:\n--\nPlease check the server, it crashes on login."},
		{"boundary a three-word request after the marker is a sentence",
			"Hi,\nThanks!\nPlease refund immediately.",
			"Hi,\nThanks!\nPlease refund immediately."},
		{"boundary a two-word line after the marker is not read as a sentence (known limit)",
			"Please refund order 8841.\nThanks!\nRefund please.",
			"Please refund order 8841."},
		{"boundary a device footer ending in a full stop is still part of a signature",
			"Please refund order 8841.\nBest,\nJohn\nSent from my iPhone using Gmail.",
			"Please refund order 8841."},
		{"boundary a capitalised signature line ending in an abbreviation is not a sentence",
			"Please refund order 8841.\nThanks,\nJohn Smith\nVP Operations, ACME Inc.",
			"Please refund order 8841."},
		{"boundary a lowercase connective in a title does not make it a sentence",
			"Please refund order 8841.\nThanks,\nJohn Smith\nHead of Sales, ACME Inc.",
			"Please refund order 8841."},
		{"boundary a punctuated signature goes",
			"Please refund order 8841.\nBest regards,\nDr. John Smith\nVP Operations, ACME Inc.\n123 Main St., Suite 400\nTel: +1 555 0100",
			"Please refund order 8841."},
		{"boundary a punctuated signature sharing a paragraph with a disclaimer goes",
			"Please refund order 8841.\nBest regards,\nDr. John Smith\nVP Operations, ACME Inc.\n123 Main St., Suite 400\nThis email is confidential and intended solely for the addressee.",
			"Please refund order 8841."},
		{"boundary a lowercase line after the marker in another script is a sentence",
			"Hi,\nThanks!\nПожалуйста верните деньги за заказ.",
			"Hi,\nThanks!\nПожалуйста верните деньги за заказ."},
		{"astral: a 60-code-point tail line is still a signature (width counts code points, not UTF-16 units)",
			"Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀",
			"Please refund order 8841."},
		{"astral: a 61-code-point tail line is text",
			"Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀",
			"Please refund order 8841.\n--\n😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := CleanBody(c.body, DefaultMaxChars); got != c.want {
				t.Errorf("CleanBody(%q) = %q, want %q", c.body, got, c.want)
			}
		})
	}
}
