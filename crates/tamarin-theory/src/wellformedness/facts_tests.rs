// Currently GPL 3.0; see README.md for licensing details.
// Derived from the upstream tamarin-prover sources referenced below.

use super::*;
use crate::elaborate::{elaborate, parse_theory_checked};
use crate::fact::counting_fact_renders;
use crate::pretty_theory::format_wf_block;
use crate::rule::ProtoRuleE;
use crate::theory::TheoryItem;
use tamarin_term::intern::intern_str;

/// The theory `src` parses and elaborates to.
fn theory(src: &str) -> Theory {
    let parsed = parse_theory_checked(src, &[], None).expect("the test theory parses");
    elaborate(&parsed).expect("the test theory elaborates")
}

fn first_rule_mut(thy: &mut Theory) -> &mut ProtoRuleE {
    thy.items
        .iter_mut()
        .find_map(|item| match item {
            TheoryItem::Rule(opr) => Some(&mut opr.rule),
            _ => None,
        })
        .expect("the test theory has a rule")
}

/// The topics of `report`, in report order.
fn topics(report: &WfReport) -> Vec<&str> {
    report.iter().map(|e| e.topic.as_str()).collect()
}

/// HS `reservedReport` (Wellformedness.hs) over a `ProtoFact` named
/// like a special fact.
///
/// No fixture can reach this report: both parsers turn every
/// capitalization of `Out`, `In`, `Fr`, `KU` and `KD` into the special fact
/// (`mkProtoFact`, Theory/Text/Parser/Fact.hs), so the test writes the
/// fact into the elaborated rule.  The expected block follows HS's code:
/// `wrappedText` of the origin line, then `$--$` and, under `nest 2`,
/// `prettyLNFact fa $-$ text ("show:" ++ show (factInfo fa))`, all under
/// `prettyWfErrorReport`'s `nest 2`.
#[test]
fn reserved_report_shows_a_proto_fact_named_like_a_special_fact() {
    let mut thy = theory(
        "theory T
begin

rule R:
  [ Fr(~k) ] --> [ St(~k) ]

end
",
    );
    let rule = first_rule_mut(&mut thy);
    let k = rule.conclusions[0].terms()[0].clone();
    rule.conclusions[0] = Fact::new(
        FactTag::Proto(Multiplicity::Linear, intern_str("Out"), 1),
        vec![k],
    );
    assert_eq!(
        format_wf_block(&fact_reports(&thy)),
        concat!(
            "/*\n",
            "WARNING: the following wellformedness checks failed!\n",
            "\n",
            "Reserved names\n",
            "==============\n",
            "\n",
            "  The Rule `R' contains facts with reserved names:\n",
            "  \n",
            "    Out( ~k )\n",
            "    show:(ProtoFact Linear \"Out\" 1,1,Linear)\n",
            "*/",
        )
    );
}

/// `fact_reports` builds a cell for every rule and lemma fact, but HS's
/// `prettyLNFact fa` / `text (show fa)` in a cell is a lazy thunk that only
/// a report forces (`extFactInfo`, Wellformedness.hs).  Rendering every
/// fact at load time costs time superlinear in its size, and overflows the
/// loading thread's stack on large terms.
#[test]
fn fact_reports_renders_no_fact_without_a_warning() {
    let thy = theory(
        "theory T
begin

rule R:
  [ Fr(~k) ] --[ Made(~k) ]-> [ St(~k) ]

rule S:
  [ St(k) ] --> [ ]

lemma made: exists-trace
  \"Ex k #i. Made(k) @ i\"

end
",
    );
    let (report, renders) = counting_fact_renders(|| fact_reports(&thy));
    assert_eq!(topics(&report), Vec::<&str>::new());
    assert_eq!(renders, 0);
}

/// The warning path still renders its facts: once each, and only those
/// the report lists.  `St` is used with arities 1 and 2 by three rule
/// facts, and `Made` with arities 1 and 2 by a rule action and a lemma
/// atom, so the report lists those five facts. `Fr(~k)` should not be rendered.
#[test]
fn fact_reports_renders_each_reported_fact_once() {
    let thy = theory(
        "theory T
begin

rule R:
  [ Fr(~k) ] --[ Made(~k) ]-> [ St(~k) ]

rule S:
  [ St(k) ] --> [ St(k, k) ]

lemma made: exists-trace
  \"Ex k #i. Made(k, k) @ i\"

end
",
    );
    let (report, renders) = counting_fact_renders(|| fact_reports(&thy));
    assert_eq!(topics(&report), vec!["Fact arity issues"]);
    assert_eq!(renders, 5);
}
