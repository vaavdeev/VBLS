# Dormancy — maximal dormancy time in anabiosis

**Monograph section:** Appendix E.4 (Table E.1), Section 12.2
**What is computed:** the maximal dormancy time by formula (12.11), t = ln(R_entry / R\*) / ν₀, for the five systems of Table E.1, and the change of the wear rate ν₀ with temperature by law (12.9) with activation energies of 1.0 and 1.35 eV. No external dataset: the values of ν₀ and of the ratio R_entry / R\* are those of Table E.1.

---

## Files

| File | Content |
|---|---|
| `dormancy_table_e4.py` | Predicted times of Table E.1; the effect of cooling from 20 to 10 °C quoted in Section 12.2; the time for *Silene stenophylla* at the permafrost temperature (−7 °C); the time for *B. subtilis* spores at −20 °C, which Appendix E.4 gives in the text, not in the table. |
| `dormancy_table_e4_output.txt` | Output of the run. |

## Result of the run

- Predicted times, in years: *B. subtilis* spores at 20 °C, 243; barley seeds at 4 °C, 26; *Artemia salina* cysts at 20 °C, 51; lotus seeds, 6963; *Silene stenophylla*, 4352 at 20 °C and 2.4·10⁵ to 9.8·10⁵ at −7 °C.
- Cooling from 20 to 10 °C lowers ν₀ by a factor of 4.05 at 1.0 eV and 6.60 at 1.35 eV.
- *B. subtilis* spores at −20 °C: 1.3·10⁵ to 1.1·10⁶ years. There is no observation at this scale.
- No observed duration in the table exceeds the prediction by more than an order of magnitude. This does not test the prediction, since the values of ν₀ are not verified and the ratio R_entry / R\* is set only to order of magnitude (Appendix E.4).

## Run

```bash
python dormancy_table_e4.py
```
Python 3 standard library only.
