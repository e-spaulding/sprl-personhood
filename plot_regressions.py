import seaborn as sns
import matplotlib.pyplot as plt 
import pandas as pd 

data_from = 'acl'  
x_measure = 'instigation-volition'
y_measure = 'instigation'
plot_regression_line = False


# read in combined results
combined_results = pd.read_csv(f'data/grouped_and_labeled_data/{data_from}_combined_results.csv')

# Get ranks if necessary
if 'rank' in y_measure and y_measure not in combined_results.columns:
    combined_results[y_measure] = combined_results[y_measure.replace('-rank', '')].rank()
if 'rank' in x_measure and x_measure not in combined_results.columns:
    combined_results[x_measure] = combined_results[x_measure.replace('-rank', '')].rank()

# optionally restrict text to certain entities
entities_to_show = ['human', 'man', 'hand', 'face', 'door', 'dog', 'horse', 'woman', 'girl', 'boy', 'god', 'army', 'line', 'hat', 'cat', 'car', 'father', 'mother', 'eye', 'hair', 'heart', 'house', 'head']
show_all_entities = True

fig, ax = plt.subplots(1, 1, figsize=(7, 5)) # 1 row, 2 columns

# plot
sns.scatterplot(ax=ax, x=x_measure, y=y_measure, data=combined_results)
if plot_regression_line:
    sns.regplot(ax=ax, x=x_measure, y=y_measure, data=combined_results)
# put text labels on some of the entities
for idx, row in combined_results.iterrows():
    if show_all_entities or row['entity'] in entities_to_show:
        ax.text(row[x_measure], row[y_measure], row['entity'])

# Generate labels
if data_from == 'coha' and 'agency' in x_measure:
    x_label = x_measure.replace('-', ' ').title() + ' (Human Survey)'
elif data_from == 'coha' and 'sentient' in x_measure:
    x_label = x_measure.replace('-', ' - ').title()
elif data_from == 'acl' and 'anthroscore' in x_measure:
    x_label = x_measure.replace('-', ' ').replace('anthroscore', 'AnthroScore').title()
elif data_from == 'acl' and 'volition' in x_measure:
    x_label = x_measure.replace('-', ' - ').title()
if 'binary' in y_measure:
    y_label = 'Strict ' + y_measure.replace('-', ' ').replace('dowty_', '').replace('_binary', '').title()
else:
    y_label = y_measure.replace('-', ' ').replace('dowty_', '').title()


ax.set_xlabel(x_label)
ax.set_ylabel(y_label)

# plt.savefig(f'pdfs/{x_measure}_vs_{y_measure}.pdf', format='pdf', bbox_inches='tight')
plt.show()