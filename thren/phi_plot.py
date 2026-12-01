import thren.big_plot as big_plot
import thren.collect as collect
import thren.formulae as formulae

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os
import json


def phi_plot(
    folder,
    y,
    color_var,
    line_var,
    constants_conditions=[],
    scatter=True,
    save=False
):
    '''
    Example :
    y = "v"
    lines_var = "sat_pos_y"
    color_var = "sat_vel_y"
    constants_conditions : for other variations
    '''

    df = collect.otf_collect_multi_df(
        folder,
        [color_var, line_var, y],
        constants_conditions=constants_conditions
    )

    table = df.pivot_table(
        index=line_var,
        columns=color_var,
        values=y,
        aggfunc="first"
    )

    line_set = table.index.tolist()
    line_set.sort()
    color_set = table.columns.tolist()
    color_set.sort()
    size = (len(line_set), len(color_set))

    data = table.to_numpy(dtype=float)

    path = os.path.join(folder, "constants.json")
    with open(path) as f:
        settings = dict(json.load(f))
    for constant in constants_conditions:
        settings[constant[0]] = constant[1]

    arrival = []
    y_val = []
    color_val = []
    for i in range(size[0]):
        line = line_set[i]
        for j in range(size[1]):
            color = color_set[j]
            if not np.isnan(data[i][j]):
                settings[line_var] = line
                settings[color_var] = color
                arrival.append(formulae.arrival_phase(settings=settings))
                y_val.append(data[i][j])
                color_val.append(color)

    color_array = np.array(color_val)
    c = color_array/max(abs(color_array))
    fig = plt.figure(figsize=(9, 9))
    ax = plt.subplot()
    plt.xlabel("Arrival phase")
    plt.ylabel(y)
    big_plot.magic_plotting(
        fig, [ax], [[arrival, y_val, None]], scatter, save=save, extra_is_spaced=True, color=c
    )
