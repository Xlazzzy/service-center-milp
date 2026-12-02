import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

# Исходные данные
H = 24
w = (0.4, 0.3, 0.3)
rng = np.random.default_rng(42)

r = rng.integers(0, 5, 12)
p = rng.integers(1, 4, 12)
d = r + rng.integers(5, 12, 12)
t = rng.integers(2, 6, (12, 3))
q = rng.random((12, 3)) > 0.25
q[:, :2] = True
B = np.array([2, 3, 1])


def run(n, m):
    R, P, D = r[:n], p[:n], d[:n]
    T, Q, A = t[:n, :m], q[:n, :m], B[:m]
    K = H * sum(P)

    # Допустимые назначения
    opts = [(i, j, s)
            for i in range(n)
            for j in range(m) if Q[i, j]
            for s in range(max(R[i], A[j]), H-T[i, j]+1)]

    N = len(opts)
    c = np.zeros(N + 2)
    c[-2:] = [w[2], -w[2]]
    rows, lo, hi = [], [], []

    def add(row, l, u):
        rows.append(row)
        lo.append(l)
        hi.append(u)

    # Ограничения модели
    for i in range(n):
        add({k: 1 for k, (a, j, s) in enumerate(opts)
             if a == i}, 1, 1)

    for j in range(m):
        for h in range(H):
            add({k: 1 for k, (i, b, s) in enumerate(opts)
                 if b == j and s <= h < s+T[i, j]}, 0, 1)

        row = {k: T[i, j]/H
               for k, (i, b, s) in enumerate(opts) if b == j}

        add(row | {N: -1}, -np.inf, -A[j]/H)
        add(row | {N+1: -1}, -A[j]/H, np.inf)

    # Целевая функция
    for k, (i, j, s) in enumerate(opts):
        C = s + T[i, j]
        c[k] = P[i] * (w[0]*(C-R[i]) +
                       w[1]*max(0, C-D[i])) / K

    mat = lil_matrix((len(rows), N+2))
    for a, row in enumerate(rows):
        for k, v in row.items():
            mat[a, k] = v

    # Расчёт показателей
    def metrics(sched):
        ids, js, starts = np.array(sched).T
        C = starts + T[ids, js]
        flow = C - R[ids]
        late = np.maximum(0, C-D[ids])
        load = A.copy()

        for i, j, s in sched:
            load[j] += T[i, j]

        return [
            np.mean(starts-R[ids]),
            np.mean(flow),
            np.count_nonzero(late),
            np.sum(P[ids]*flow),
            np.sum(P[ids]*late),
            np.ptp(load)/H,
            np.mean(load)/H
        ]

    def show(name, v):
        print(f"\n{name}:")
        print(f"  Ожидание: {v[0]:.2f} ч | Время в системе: {v[1]:.2f} ч")
        print(f"  Просрочка: {v[2]} из {n} ({v[2]/n:.2%})")
        print(f"  Взвешенное время: {v[3]} | Взвешенная просрочка: {v[4]}")
        print(f"  Загрузка: {v[6]:.2%} | Разброс: {v[5]*100:.2f} п. п.")

    # Базовые алгоритмы
    fifo = None

    for name in ("FIFO", "LOAD"):
        avail, load = A.copy(), A.copy()
        sched = []

        for i in sorted(range(n), key=lambda i: (R[i], i)):
            cand = [j for j in range(m) if Q[i, j]
                    and max(R[i], avail[j])+T[i, j] <= H]

            if not cand:
                break

            j = min(cand, key=lambda j:
                    (max(R[i], avail[j]), j) if name == "FIFO"
                    else (load[j], j))

            s = max(R[i], avail[j])
            sched.append((i, j, s))
            avail[j] = s + T[i, j]
            load[j] += T[i, j]

        if len(sched) == n:
            v = metrics(sched)
            show(name, v)
            if name == "FIFO":
                fifo = v
        else:
            print(f"\n{name}: полное расписание не получено.")

    # Оптимизация MILP
    res = milp(
        c,
        integrality=np.r_[np.ones(N), 0, 0],
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(mat.tocsr(), lo, hi),
        options={"time_limit": 8, "mip_rel_gap": 0.0001}
    )

    if res.x is None:
        print("\nMILP: допустимое решение не получено.")
        return

    sched = [o for k, o in enumerate(opts) if res.x[k] > 0.5]

    if len(sched) != n:
        print("\nMILP: неполное расписание.")
        return

    v = metrics(sched)
    show("MILP", v)

    status = {
        0: "Оптимальное решение",
        1: "Оптимальность не доказана"
    }

    print(f"  Статус: {status.get(res.status, res.message)}")

    gap = getattr(res, "mip_gap", None)
    if gap is not None and np.isfinite(gap):
        print(f"  Разрыв оптимальности: {gap:.2%}")

    # Сравнение с FIFO
    if fifo is not None:
        print("\nЭффективность MILP относительно FIFO:")

        for label, k in [
            ("Время в системе", 1),
            ("Количество просрочек", 2),
            ("Взвешенная просрочка", 4)
        ]:
            if fifo[k] > 0:
                print(f"  {label}: {(fifo[k]-v[k])/fifo[k]:+.2%} сокращения")


if __name__ == "__main__":
    print("ВЫЧИСЛИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ")
    print(f"Горизонт: {H} ч | Seed: 42 | Веса: {w}")

    scenarios = [
        ("Базовая нагрузка", 8, 3),
        ("Повышенная нагрузка", 12, 3),
        ("Ограниченность персонала", 12, 2)
    ]

    for k, (title, n, m) in enumerate(scenarios, 1):
        print("\n" + "=" * 60)
        print(f"Сценарий {k}. {title}")
        print(f"Заявок: {n} | Специалистов: {m}")
        run(n, m)
