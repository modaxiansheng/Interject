"""CPU test of exp2.py: gradient of the outcome loss against finite differences, class weights, and behaviour when all labels are equal."""
import ast, math, os, torch, torch.nn.functional as F
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp2.py")).read(); ns = dict(torch=torch, F=F)
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("bce", "class_weights"): exec(compile(ast.Module([n], []), "exp2", "exec"), ns)
bce, cw = ns["bce"], ns["class_weights"]; y = torch.tensor([1., 0., .5, 1.], dtype=torch.float64); w1, w0 = cw(y.tolist()); assert abs(w1 * y.mean() - w0 * (1 - y.mean())) < 1e-12 and abs(w1 * y.mean() + w0 * (1 - y.mean()) - 1) < 1e-12
v = torch.tensor([.7, -3., 2., -8., math.log(.1), .3], dtype=torch.float64, requires_grad=True); f = lambda v: bce(v[:4], y, v[4], v[5], w1, w0); f(v).backward()
for i in range(6):
    e = torch.zeros(6, dtype=torch.float64); e[i] = 1e-6; n = (f(v.detach() + e) - f(v.detach() - e)) / 2e-6; assert abs(n - v.grad[i]) < 1e-7, (i, n, v.grad[i])
assert v.grad[0] < 0 < v.grad[1] and v.grad[3] < 0; assert cw([1., 1.]) == (1., 1.) and cw([0., 0.]) == (1., 1.) and cw([.5, .5]) == (1., 1.)
for c in (0., .5, 1.):      # all-equal labels: free score, scale and bias stay finite and the loss reaches the label entropy
    s = torch.zeros(8, requires_grad=True); a = torch.tensor(math.log(.1), requires_grad=True); b = torch.zeros((), requires_grad=True); o = torch.optim.Adam([s, a, b], 1e-1); yy = torch.full((8,), c)
    for _ in range(3000): o.zero_grad(); L = bce(s, yy, a, b, *cw([c] * 8)); L.backward(); o.step()
    assert all(torch.isfinite(t).all() for t in (s, a, b)) and abs(float(L) - (math.log(2) if c == .5 else 0)) < 1e-2 and s.std() < 1e-6; print("all labels", c, "loss", round(float(L), 5), "score", round(float(s[0]), 3), "scale", round(float(a.exp()), 3), "bias", round(float(b), 3))
print("TEST_LOSS_PASS")
