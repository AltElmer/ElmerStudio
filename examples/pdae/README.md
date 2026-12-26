# pdae-asymp examples

Small models solved by the [pdae-asymp](https://github.com/Foadsf/pdae-asymp) backend, which uses Taylor polynomials and no mesh. They are the models of the [tutorial](../../docs/modules/tutorials/pages/pdae.adoc), and the comparison with closed forms and with Elmer in the [user guide](../../docs/modules/user-guide/pages/pdae.adoc) is what `run.py --elmer` prints.

| Model | What it shows |
|---|---|
| `heated_plate` | even heating, fixed edges; double sine series |
| `hollow_cylinder` | curved outline; exact logarithm |
| `two_materials` | two parts joined by conditions on their common edge |
| `plate_with_hole` | plane stress, stress concentration |
| `heating_up` | time dependent, from rest |
| `cooled_slab` | time dependent with a jump at the start: stays **not converged**, on purpose |
| `cantilever_modes` | eigenfrequencies |
| `heated_block` | 3D conduction with a heat flux and convection |
| `cooling_fin.pmo` | a model file written by hand: *File > Open* in Elmer Studio, then *Run* |

## Running

Install the solver once (into Elmer Studio's data folder), then run the models from the repository root:

```bash
python -m elmerstudio.core.backends.pdae.install install
python examples/pdae/run.py                          # all of them
python examples/pdae/run.py hollow_cylinder --elmer  # one, compared with Elmer
python examples/pdae/run.py two_materials --save     # writes two_materials.esm, to open in Elmer Studio
```

`models.py` builds the models through the Python API; the same functions work with every other backend that supports them.
