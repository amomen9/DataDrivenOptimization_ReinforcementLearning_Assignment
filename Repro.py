import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


SOURCE_FILE = "data.xlsx"
OUTPUT_FILE = "replacement_policy_iteration.xlsx"


def load_data_from_excel(path: str):
    """
    Expect the original workbook layout:
    row 3: headers
    rows 4..44: ages 0..40 in col A, then C,T,E,p in B,C,D,E
    """
    wb = load_workbook(path, data_only=True)
    ws = wb.active

    data = {}
    for r in range(4, 45):  # rows for age 0..40
        age = ws[f"A{r}"].value
        C = ws[f"B{r}"].value
        T = ws[f"C{r}"].value
        E = ws[f"D{r}"].value
        p = ws[f"E{r}"].value
        if age is None:
            continue
        data[int(age)] = {
            "C": float(C),
            "T": float(T),
            "E": float(E),
            "p": float(p),
        }
    return wb, ws, data


def policy_action_to_label(action):
    """Internal action format:
       ('K', None) for keep
       ('R', j) for replace with age j
    """
    if action[0] == "K":
        return "K"
    return int(action[1])


def all_actions():
    """Requested output columns include Rep_0 ... Rep_40."""
    acts = [("K", None)]
    for j in range(0, 41):
        acts.append(("R", j))
    return acts


def action_reward_and_transitions(i, action, data):
    """
    Returns:
      q  : immediate reward
      trans: dict {next_state: probability}
    Model from the book:
      Keep at state i:
          g + v_i = -E_i + p_i v_{i+1} + (1-p_i) v_40
      Replace with age j:
          g + v_i = T_i - C_j - E_j + p_j v_{j+1} + (1-p_j) v_40
    With v_40 = 0 as reference state.
    States are 1..40.
    """
    if action[0] == "K":
        q = -data[i]["E"]
        p = data[i]["p"]
        next_if_survive = min(i + 1, 40)
        trans = {next_if_survive: p, 40: 1.0 - p}
        return q, trans

    j = action[1]
    q = data[i]["T"] - data[j]["C"] - data[j]["E"]
    p = data[j]["p"]
    next_if_survive = min(j + 1, 40)
    trans = {next_if_survive: p, 40: 1.0 - p}
    return q, trans


def evaluate_policy(policy, data):
    """
    True policy evaluation:
      Solve for g and v_1..v_39 with v_40 = 0.
      Equations for i=1..39:
          g + v_i - sum_j p_ij v_j = q_i
      One extra equation for i=40:
          g - sum_j p_40j v_j = q_40   since v_40 = 0
      Unknown vector x = [g, v_1, ..., v_39]
    """
    n = 40  # states 1..40
    # unknowns: g + v1..v39 => 40 unknowns
    A = np.zeros((40, 40), dtype=float)
    b = np.zeros(40, dtype=float)

    # rows 0..38 correspond to states 1..39
    for row_idx, i in enumerate(range(1, 40)):
        q, trans = action_reward_and_transitions(i, policy[i], data)

        # coefficient of g
        A[row_idx, 0] = 1.0

        # coefficient of v_i
        A[row_idx, i] = 1.0  # because col 1=v1, col 2=v2, ..., col39=v39

        # subtract transition terms for v_1..v_39
        for s, prob in trans.items():
            if 1 <= s <= 39:
                A[row_idx, s] -= prob
            # if s == 40, v_40 = 0, so nothing added to A

        b[row_idx] = q

    # last row uses state 40 equation with v_40 = 0
    i = 40
    q, trans = action_reward_and_transitions(i, policy[i], data)
    A[39, 0] = 1.0  # g coefficient
    for s, prob in trans.items():
        if 1 <= s <= 39:
            A[39, s] -= prob
    b[39] = q

    x = np.linalg.solve(A, b)

    g = x[0]
    values = {40: 0.0}
    for s in range(1, 40):
        values[s] = x[s]

    return g, values


def compute_action_value(i, action, g, values, data):
    """
    Action comparison value for policy improvement:
      q_i^a + sum_j p_ij^a v_j
    Do NOT subtract g here when comparing actions.
    """
    q, trans = action_reward_and_transitions(i, action, data)
    future = 0.0
    for s, prob in trans.items():
        future += prob * values.get(s, 0.0)  # v_40 = 0
    return q + future


def improve_policy(values, data):
    """
    For each state, compare all actions and choose the best.
    Tie-break:
      1) prefer Keep if tied
      2) otherwise choose smaller replacement age
    Returns:
      best_policy
      best_raw_value   = max_a [q + Pv]
      action_table     = per-state per-action values, for Excel export
    """
    acts = all_actions()
    best_policy = {}
    best_raw_value = {}
    action_table = {}

    for i in range(1, 41):
        row_vals = {}
        for act in acts:
            label = "K" if act[0] == "K" else f"Rep_{act[1]}"
            row_vals[label] = compute_action_value(i, act, None, values, data)

        # tie-break
        max_val = max(row_vals.values())
        best_labels = [k for k, v in row_vals.items() if abs(v - max_val) < 1e-9]

        if "K" in best_labels:
            chosen_label = "K"
            chosen_action = ("K", None)
        else:
            rep_ages = sorted(int(lbl.split("_")[1]) for lbl in best_labels)
            chosen_age = rep_ages[0]
            chosen_label = f"Rep_{chosen_age}"
            chosen_action = ("R", chosen_age)

        best_policy[i] = chosen_action
        best_raw_value[i] = max_val
        action_table[i] = row_vals

    return best_policy, best_raw_value, action_table


def copy_original_data_sheet(src_wb, src_ws, out_wb):
    ws = out_wb.active
    ws.title = "Data"
    for row in src_ws.iter_rows():
        for cell in row:
            ws[cell.coordinate] = cell.value
    return ws


def write_iter0_sheet(out_wb, initial_policy, initial_values):
    ws = out_wb.create_sheet("Iter_0")
    ws["A1"] = "Initialization"
    ws["A1"].font = Font(bold=True, size=13)

    headers = ["State", "Current Policy", "Current Value"]
    for c, h in enumerate(headers, start=1):
        ws.cell(3, c).value = h
        ws.cell(3, c).font = Font(bold=True, color="FFFFFF")
        ws.cell(3, c).fill = PatternFill("solid", fgColor="1F4E78")
        ws.cell(3, c).alignment = Alignment(horizontal="center")

    for i in range(1, 41):
        r = i + 3
        ws.cell(r, 1).value = i
        ws.cell(r, 2).value = policy_action_to_label(initial_policy[i])
        ws.cell(r, 3).value = round(initial_values[i], 2)

    ws.freeze_panes = "A4"
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 14
    return ws


def write_iteration_sheet(out_wb, iter_num, g, prev_policy, prev_values, action_table,
                          best_raw_value, next_policy):
    ws = out_wb.create_sheet(f"Iter_{iter_num}")

    ws["A1"] = f"Iteration {iter_num}"
    ws["A1"].font = Font(bold=True, size=13)
    ws["B1"] = "Gain"
    ws["B1"].font = Font(bold=True)
    ws["B1"].fill = PatternFill("solid", fgColor="FFF2CC")
    ws["C1"] = round(g, 2)
    ws["C1"].fill = PatternFill("solid", fgColor="FFF2CC")

    headers = ["State", "Current Policy", "Current Value", "Keep"]
    headers += [f"Rep_{j}" for j in range(0, 41)]
    headers += ["Best Value", "Best Action"]

    for c, h in enumerate(headers, start=1):
        ws.cell(3, c).value = h
        ws.cell(3, c).font = Font(bold=True, color="FFFFFF")
        ws.cell(3, c).fill = PatternFill("solid", fgColor="1F4E78")
        ws.cell(3, c).alignment = Alignment(horizontal="center")

    for i in range(1, 41):
        r = i + 3

        ws.cell(r, 1).value = i
        ws.cell(r, 2).value = policy_action_to_label(prev_policy[i])
        ws.cell(r, 3).value = round(prev_values[i], 2)

        ws.cell(r, 4).value = round(action_table[i]["K"], 2)

        for j in range(0, 41):
            col = 5 + j
            ws.cell(r, col).value = round(action_table[i][f"Rep_{j}"], 2)

        # book-style displayed value under improved policy with same normalization v40=0
        displayed_best_value = best_raw_value[i] - g
        ws.cell(r, 46).value = round(displayed_best_value, 2)
        ws.cell(r, 47).value = policy_action_to_label(next_policy[i])

    ws.freeze_panes = "D4"

    widths = {1: 8, 2: 16, 3: 14}
    for c in range(4, 46):
        widths[c] = 11
    widths[46] = 12
    widths[47] = 12
    for c, w in widths.items():
        ws.column_dimensions[get_column_letter(c)].width = w

    return ws


def main():
    src_wb, src_ws, data = load_data_from_excel(SOURCE_FILE)

    # initial policy to match the book's first step:
    # maximize immediate reward only
    # keep reward = -E_i
    # replace reward j = T_i - C_j - E_j
    initial_policy = {}
    for i in range(1, 41):
        best_act = ("K", None)
        best_val = -data[i]["E"]

        for j in range(0, 41):
            rep_val = data[i]["T"] - data[j]["C"] - data[j]["E"]
            if rep_val > best_val + 1e-9:
                best_val = rep_val
                best_act = ("R", j)

        initial_policy[i] = best_act

    initial_values = {i: 0.0 for i in range(1, 41)}

    # create output workbook
    from openpyxl import Workbook
    out_wb = Workbook()
    copy_original_data_sheet(src_wb, src_ws, out_wb)
    write_iter0_sheet(out_wb, initial_policy, initial_values)

    current_policy = initial_policy.copy()
    current_values = initial_values.copy()

    for iter_num in range(1, 8):
        # 1) policy evaluation
        g, evaluated_values = evaluate_policy(current_policy, data)

        # 2) policy improvement
        next_policy, best_raw_value, action_table = improve_policy(evaluated_values, data)

        # write iteration sheet
        write_iteration_sheet(
            out_wb=out_wb,
            iter_num=iter_num,
            g=g,
            prev_policy=current_policy,
            prev_values=evaluated_values,
            action_table=action_table,
            best_raw_value=best_raw_value,
            next_policy=next_policy,
        )

        current_policy = next_policy
        current_values = evaluated_values

    out_wb.save(OUTPUT_FILE)
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()