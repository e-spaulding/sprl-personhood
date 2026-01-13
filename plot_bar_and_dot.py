'''
Functions to recreate Figs 1, 6, and 7 in the paper (from the Reddit data)
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_scores_for_all_entities_small_multiples(
    property_names,
    dfs_with_means,
    subreddit_name,
    use_binary_scoring=False,
    n_threshold=50,
    error_threshold=0.1,
    require_all_properties=False,
    remove_plural_entities=True,
    entity_sort_property=None,
    colors=None,
    figsize_width=10,
    row_height=0.28,
    wspace=0.05,   # horizontal spacing between panels
    hspace=0.02,
):

    df = dfs_with_means[subreddit_name].copy()
    flag = "binary_" if use_binary_scoring else ""

    if isinstance(property_names, str):
        property_names = [property_names]
    if not property_names:
        raise ValueError("property_names must contain at least one property.")

    if entity_sort_property is None:
        entity_sort_property = property_names[0]

    # Colors
    if colors is None:
        cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        colors = {p: cycle[i % len(cycle)] for i, p in enumerate(property_names)}
    elif isinstance(colors, (list, tuple)):
        colors = {p: c for p, c in zip(property_names, colors)}
    # else assume dict

    # Build per-property filtered frames
    prop_frames = {}
    for prop in property_names:
        pf = df[df["property"] == prop].copy()
        if pf.empty:
            continue

        pf["mean"] = pf[f"{flag}mean_score"].astype(float)
        pf["err"] = (pf[f"{flag}upper_ci"] - pf[f"{flag}mean_score"]).astype(float)

        pf = pf[pf["n"] >= n_threshold]
        pf = pf[(pf["err"] <= error_threshold) & (pf["err"] > 0)]

        prop_frames[prop] = pf[["entity", "mean", "err"]]

    if not prop_frames:
        raise ValueError("No data left after filtering for the requested properties.")

    # Determine which entities to keep
    entity_sets = {p: set(pf["entity"].tolist()) for p, pf in prop_frames.items()}
    if require_all_properties:
        keep_entities = set.intersection(*entity_sets.values())
    else:
        keep_entities = set().union(*entity_sets.values())

    if not keep_entities:
        raise ValueError("No entities remain after applying filters.")
    
    if remove_plural_entities: # for a more concise figure
        def is_plural(entity):
            e = entity.strip().lower()
            # heuristic rules:
            if e.endswith("s") and not e.endswith("ss"):
                return True
            if "," in e or " and " in e:
                return True
            return False

        keep_entities = {e for e in keep_entities if not is_plural(e)}

        if not keep_entities:
            raise ValueError("All entities were removed by plural-entity filtering.")

    # entities = sorted(keep_entities)

    entities = sorted(keep_entities)

    # Wide tables
    wide_mean = pd.DataFrame(index=entities, columns=property_names, dtype=float)
    wide_err  = pd.DataFrame(index=entities, columns=property_names, dtype=float)

    for prop, pf in prop_frames.items():
        pf = pf.set_index("entity")
        idx = pf.index.intersection(wide_mean.index)
        wide_mean.loc[idx, prop] = pf.loc[idx, "mean"]
        wide_err.loc[idx, prop]  = pf.loc[idx, "err"]

    # Sort entities by chosen property
    sort_prop = entity_sort_property if entity_sort_property in wide_mean.columns else property_names[0]
    entities_sorted = (
        wide_mean[sort_prop]
        .fillna(-np.inf)
        .sort_values(ascending=True)
        .index.tolist()
    )

    wide_mean = wide_mean.loc[entities_sorted]
    wide_err  = wide_err.loc[entities_sorted]

    y = np.arange(len(entities_sorted))

    # Figure size
    fig_h = max(4, len(entities_sorted) * row_height)
    fig, axes = plt.subplots(
        1, len(property_names),
        figsize=(figsize_width, fig_h),
        sharey=True,
        sharex=True
    )

    if len(property_names) == 1:
        axes = [axes]

    # Determine tight x-limits across all properties
    global_min = np.nanmin(wide_mean.values - wide_err.values)
    global_max = np.nanmax(wide_mean.values + wide_err.values)
    pad = (global_max - global_min) * 0.0001
    xlim = (global_min - pad, global_max + pad)

    for ax, prop in zip(axes, property_names):
        means = wide_mean[prop].values
        errs  = wide_err[prop].values
        mask = ~np.isnan(means)

        ax.barh(
            y[mask],
            means[mask],
            xerr=errs[mask],
            color=colors.get(prop, None),
            height=0.8,
            error_kw=dict(elinewidth=1.5, capsize=0),
        )

        ax.set_xlabel(prop.replace("dowty_", "").replace("proto_", "").replace("_", " ").title(), fontsize=12)
        ax.set_xlim(xlim)

        ax.set_axisbelow(True)
        ax.grid(axis="x", color="0.85", linestyle="-", linewidth=0.8)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    # Y labels only on the left
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(entities_sorted)

    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    
    plt.subplots_adjust(wspace=wspace, hspace=hspace)
    # plt.savefig(f'{subreddit_name}_{"_".join(property_names)}_small_multiples.pdf', dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparison_of_one_property(property_name, entity, dfs_with_means, use_binary_scoring=False, error_threshold=0.05, n_threshold=50):
    renamed = {'top_20': 'Top 20 Subreddits', 'ai_companion': 'AI Companion Subreddits', 'general_ai': 'General AI Subreddits'}

    if use_binary_scoring:
        flag = 'binary_'
    else:
        flag = ''

    # only keep the labels where the entity exists
    labels = [label for label in dfs_with_means.keys() 
              if not dfs_with_means[label][
                  (dfs_with_means[label]['entity'] == entity) & 
                  (dfs_with_means[label]['property'] == property_name)
              ].empty]
    
    means = [
        dfs_with_means[category_name][
            (dfs_with_means[category_name]['entity'] == entity) & 
            (dfs_with_means[category_name]['property'] == property_name)
        ][f'{flag}mean_score'].values[0]
        for category_name in labels
    ]
    errors = [
        dfs_with_means[category_name][
            (dfs_with_means[category_name]['entity'] == entity) & 
            (dfs_with_means[category_name]['property'] == property_name)
        ][f'{flag}upper_ci'].values[0] -
        dfs_with_means[category_name][
            (dfs_with_means[category_name]['entity'] == entity) & 
            (dfs_with_means[category_name]['property'] == property_name)
        ][f'{flag}mean_score'].values[0]
        for category_name in labels
    ]

    # only keep labels with at least n_threshold arguments
    filtered_labels = []
    filtered_means = []
    filtered_errors = []
    for label, mean, error in zip(labels, means, errors):
        n = dfs_with_means[label][(dfs_with_means[label]['entity'] == entity) & (dfs_with_means[label]['property'] == property_name)]['n'].values[0]
        if n >= n_threshold:
            filtered_labels.append(label)
            filtered_means.append(mean)
            filtered_errors.append(error)
    labels = filtered_labels
    means = filtered_means
    errors = filtered_errors

    # only keep means with an error under a certain threshold
    filtered_labels = []
    filtered_means = []
    filtered_errors = []
    for label, mean, error in zip(labels, means, errors):
        if error <= error_threshold and error != 0: # if error == 0, it probably means there was only one observation
            filtered_labels.append(label)
            filtered_means.append(mean)
            filtered_errors.append(error)

    labels = filtered_labels
    means = filtered_means
    errors = filtered_errors

    # if there are only three labels, then sort sort labels, means, and errors by ai_companion, general_ai, top_20
    if len(labels) == 3:
        order = ['ai_companion', 'general_ai', 'top_20']
        sorted_indices = [labels.index(o) for o in order]
    else:
        # sort by means descending
        sorted_indices = np.argsort(means)[::-1]
    
    labels = [labels[i] for i in sorted_indices]
    means = [means[i] for i in sorted_indices]
    errors = [errors[i] for i in sorted_indices]

    # Make ai_companion orange and the rest blue
    colors = []
    for label in labels:
        if label == 'ai_companion':
            colors.append('#fc8d62')
        else:
            colors.append('#8da0cb')

    # y positions for scatter
    y_pos = np.arange(len(labels))

    # make the plot taller
    fig, ax = plt.subplots(figsize=(8, max(2, len(labels) * 0.175)))

    # background grid
    ax.set_axisbelow(True)  # put grid behind points
    ax.grid(
        axis='both',           # only vertical grid lines
        color='0.85',       # light gray
        linestyle='-',
        linewidth=0.8
    )
    
    # draw each point+errorbar with the same color
    for x, y, err, c in zip(means, y_pos, errors, colors):
        ax.errorbar(
            x, y, xerr=err,
            fmt='o',
            color=c,      # marker color
            ecolor=c,     # error bar color
            elinewidth=2,
            capsize=0,
            markersize=20,
            linestyle='none',
            zorder=3
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([renamed.get(label, label) for label in labels], fontstyle='italic', fontdict={'size': 20})
    # ax.set_xticks(np.arange(0, 1.1, 0.1))

    if property_name == 'sentient':
        desc = 'Ascribed sentience'
    elif property_name == 'dowty_proto_agent':
        desc = 'Ascribed agency'
    elif property_name == 'dowty_instrument' and use_binary_scoring:
        desc = 'Strict Instrument'
    else:
        desc = f'Ascribed {property_name}'

    ax.set_xlabel(f'{desc} for "{entity}"', fontdict={'size': 24})
    # increase xtick font size, round to 2 decimal places
    ax.set_xticklabels([f'{x:.2f}' for x in ax.get_xticks()], fontdict={'size': 16})
    ax.tick_params(axis='x', labelsize=16)
    ax.margins(y=0.25)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.show()

###############################################################################################################################################
dfs_with_means = {}

categories = ['ai_companion', 'general_ai', 'top_20']

for category in categories:
    df = pd.read_csv(f'data/grouped-and-labeled-data/{category}_entity_scores.csv')
    # check if empty
    if df.empty:
        continue
    dfs_with_means[category] = df

# Figure 1
plot_comparison_of_one_property('sentient', 'bot', dfs_with_means, error_threshold=2, n_threshold=50, use_binary_scoring=False)

# Figure 6
plot_scores_for_all_entities_small_multiples(
    property_names=["sentient", "awareness", "instigation", "volition"],
    dfs_with_means=dfs_with_means,
    subreddit_name="ai_companion",
    use_binary_scoring=False,
    n_threshold=50,
    error_threshold=0.2,
    require_all_properties=False,
    remove_plural_entities=True,
    entity_sort_property="sentient",
    colors={
        "sentient": "#fc8d62",
        "volition": "#8da0cb",
        "instigation": "#66c2a5",
        "awareness": "#e78ac3"
    },
    figsize_width=12,
    row_height=0.25,
    wspace=0.05
)
