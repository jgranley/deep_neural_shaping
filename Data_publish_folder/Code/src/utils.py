from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity
# NOTE: `ot` (POT, Python Optimal Transport) is imported lazily inside the only
# function that needs it (distance_between_rec / calc_EMD). This lets the rest of
# this module — and the Fig3-5 notebook — import and run without POT installed.
import math
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import pandas as pd
from scipy.stats import ttest_rel, wilcoxon, ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.anova import AnovaRM
from statsmodels.formula.api import ols



def calc_r2(y_pred, y_true, channels=None, multioutput='uniform_average', axis=0):
    """
    Calculate the R^2 score for the given predictions and true values.

    Parameters
    ----------
    y_pred : np.ndarray
        The predicted values of shape (n_samples, n_channels).
    y_true : np.ndarray
        The true values of shape (n_samples, n_channels).
    channels : list of int, optional
        The indices of the channels to calculate the R^2 score for. 
        If None, calculate the R^2 score for all channels.
    multioutput : str, optional
        The strategy for calculating the R^2 score for multiple channels.
        Options are 'raw_values', 'uniform_average', 'variance_weighted'.
    axis : int, optional
        The axis along which to calculate the R^2 score. Defaults to 0, meaning
        the R^2 score is calculated for each channel and averaged across samples.

    Returns
    -------
    r2 : float
        The R^2 score.
    """
    if len(y_pred.shape) != 2:
        if axis == 0:
            raise ValueError('y_pred must be 2D (n_samples, n_channels)')
        else:
            y_pred = y_pred.reshape(1, -1)
            y_true = y_true.reshape(1, -1)
    # select just the relevant electrodes
    if channels is not None:
        y_pred_subset = y_pred[:, channels]
        y_true_subset = y_true[:, channels]
    else:
        y_pred_subset = y_pred
        y_true_subset = y_true
    if axis == 1:
        y_pred_subset = y_pred_subset.T
        y_true_subset = y_true_subset.T
    elif axis != 0:
        raise ValueError('axis must be 0 or 1')

    r2 = r2_score(y_true_subset, y_pred_subset, multioutput=multioutput)
    return r2

def calc_cosine_similarity(y_pred, y_true, channels=None, aggregate='mean'):
    """
    Calculate the cosine similarity between the given predictions and true values.

    Parameters
    ----------
    y_pred : np.ndarray
        The predicted values of shape (n_samples, n_channels).
    y_true : np.ndarray
        The true values of shape (n_samples, n_channels).
    channels : list of int, optional
        The indices of the channels to calculate the cosine similarity for. 
        If None, calculate the cosine similarity for all channels.

    Returns
    -------
    cos_sim : np.ndarray
        The cosine similarity between the predicted and true values.
    """
    if len(y_pred.shape) == 1:
        y_pred = y_pred.reshape(1, -1)
    if len(y_true.shape) == 1:
        y_true = y_true.reshape(1, -1)
    # select just the relevant electrodes
    if channels is not None:
        y_pred_subset = y_pred[:, channels]
        y_true_subset = y_true[:, channels]
    else:
        y_pred_subset = y_pred
        y_true_subset = y_true

    cos_sim = cosine_similarity(y_true_subset, y_pred_subset)
    cos_sim = np.diag(cos_sim)
    if aggregate == 'mean':
        cos_sim = np.nanmean(cos_sim)
    elif aggregate == 'sum':
        cos_sim = np.nansum(cos_sim)
    elif aggregate == 'median':
        cos_sim = np.nanmedian(cos_sim)
    return cos_sim

def get_distance_between_electrodes():
    """
    Returns a 96x96 matrix of distances between electrodes (mm).
    """
    distance = np.zeros([100,100])
    index1 = -1
    index2 = -1
    for i in range(10):
        for j in range(10):
            p1=[i,j]
            index1=index1+1
            index2=-1
            for ii in range(10):
                for jj in range(10):
                    p2 = [ii,jj]
                    index2 = index2+1
                    distance[index1,index2] = math.dist(p1,p2)
    null = np.array([0,9,90,99])
    distance = np.delete(distance,null,axis = 0)
    distance = np.delete(distance,null,axis = 1)
    distance = distance * 0.4
    return distance


def distance_between_rec(x1, x2, blur=0.01, p=2, C=None, check_empty=True):
    """
    Calculate the distance between two neural activity vectors using the optimal transport plan.
    AKA the Earth Mover's Distance (EMD).

    Parameters
    ----------
    x1 : np.ndarray
        The first neural activity vector.
    x2 : np.ndarray
        The second neural activity vector.
    blur : float, optional
        The amount of blur to apply to the cost matrix.
    p : int, optional
        The norm to use for the distance calculation.
    C : np.ndarray, optional
        The cost matrix for the transport plan.
    check_empty : bool, optional
        Whether to check if the stimulations are empty before calculating the distance.

    Returns
    -------
    transport_distance : float
        The distance between the two neural activity vectors.
    """
    if C is None:
        C = get_distance_between_electrodes()
    # Check if the stimulations are empty
    # if (np.sum(x1) == 0 or np.sum(x2) == 0) and check_empty:
        # return np.nan
    x1 = np.copy(x1)
    x2 = np.copy(x2)
    if (np.all(x1 == 0) or np.all(x2 == 0)) and check_empty:
        # add 1
        x1 += 1
        x2 += 1
    


    # Shift vectors to be non-negative
    min_value = min(np.min(x1), np.min(x2))
    if min_value < 0:
        x1 -= min_value
        x2 -= min_value
    #

    # Rescale the cost matrix according to the sums of x1 and x2
    total_mass_x1 = np.sum(x1)
    total_mass_x2 = np.sum(x2)
    total_mass = max(total_mass_x1, total_mass_x2)
    # # Normalize the vectors to sum to 1 (necessary for optimal transport)
    x1 = x1 / np.sum(x1)
    x2 = x2 / np.sum(x2)
    scaled_C = C * total_mass

    # Compute the optimal transport plan using the rescaled cost matrix
    try:
        import ot  # POT — only required for the EMD/transport-distance metric
        transport_distance = ot.emd2(x1, x2, scaled_C)
        return transport_distance
    except Exception as e:
        print(f"Error computing transport plan: {e}")
        return np.nan
    

def calc_EMD(y_pred, y_true, channels=None, aggregate='mean'):
    """
    Calculates the Earth Mover's Distance (EMD) between the given predictions and true values.

    Parameters
    ----------
    y_pred : np.ndarray
        The predicted values of shape (n_samples, n_channels).
    y_true : np.ndarray
        The true values of shape (n_samples, n_channels).
    channels : list of int, optional
        The indices of the channels to calculate the EMD for. 
        If None, calculate the EMD for all channels.
    
    Returns
    -------
    emd : float or np.ndarray
        The EMD between the predicted and true values.
    """
    if len(y_pred.shape) == 1:
        y_pred = y_pred.reshape(1, -1)
    if len(y_true.shape) == 1:
        y_true = y_true.reshape(1, -1)
    # select just the relevant electrodes
    electrode_distances = get_distance_between_electrodes()
    if channels is not None:
        y_pred_subset = y_pred[:, channels]
        y_true_subset = y_true[:, channels]
        electrode_distances = electrode_distances[channels][:, channels]
    else:
        y_pred_subset = y_pred
        y_true_subset = y_true

    emd = np.zeros(y_true_subset.shape[0])
    for i in range(y_true_subset.shape[0]):
        emd[i] = distance_between_rec(y_true_subset[i], y_pred_subset[i], C=electrode_distances)

    if aggregate == 'mean':
        emd = np.nanmean(emd)
    elif aggregate == 'sum':
        emd = np.nansum(emd)
    elif aggregate == 'median':
        emd = np.nanmedian(emd)
    return emd

def calc_mse(y_pred, y_true, channels=None, aggregate='mean', average_channels=True):
    """
    Calculate the mean squared error between the given predictions and true values.

    Parameters
    ----------
    y_pred : np.ndarray
        The predicted values of shape (n_samples, n_channels).
    y_true : np.ndarray
        The true values of shape (n_samples, n_channels).
    channels : list of int, optional
        The indices of the channels to calculate the MSE for. 
        If None, calculate the MSE for all channels.

    Returns
    -------
    mse : float
        The mean squared error between the predicted and true values.
    """
    # select just the relevant electrodes
    if len(y_pred.shape) == 1:
        y_pred = y_pred.reshape(1, -1)
    if len(y_true.shape) == 1:
        y_true = y_true.reshape(1, -1)
    if channels is not None:
        y_pred_subset = y_pred[:, channels]
        y_true_subset = y_true[:, channels]
    else:
        y_pred_subset = y_pred
        y_true_subset = y_true

    mse = (y_true_subset - y_pred_subset) ** 2
    if average_channels:
        mse = np.mean(mse, axis=-1)
    if aggregate == 'mean':
        mse = np.mean(mse, axis=0)
    elif aggregate == 'sum':
        mse = np.sum(mse, axis=0)
    elif aggregate == 'median':
        mse = np.median(mse, axis=0)
    return mse






# Define the function to perform ANOVA and post-hoc comparisons
def perform_anova_and_posthoc(subset_data, metric, specific_techniques, response_names):
    """
    Perform repeated measures ANOVA and post-hoc pairwise comparisons.
    
    Parameters:
        subset_data (pd.DataFrame): The filtered subset of data to analyze.
        metric (str): The metric to analyze (e.g., 'mse').
        specific_techniques (list): List of specific techniques for pairwise comparison.
        response_names (list): List of all response methods in the dataset.
    
    Returns:
        rm_anova (AnovaRM): ANOVA results object.
        results_df (pd.DataFrame): DataFrame with post-hoc pairwise comparison results.
    """
    # Prepare the data for analysis
    anova_data = pd.DataFrame({
        'target_id': subset_data['target_id'],
        'method': subset_data['name'],
        'measurement': subset_data[metric]
    })

    # Aggregate data to ensure one measurement per target_id and method
    aggregated_data = anova_data.groupby(['target_id', 'method']).agg({'measurement': 'mean'}).reset_index()

    # Perform repeated measures ANOVA
    rm_anova = AnovaRM(aggregated_data, 'measurement', 'target_id', within=['method']).fit()

    # Get model predicted values for residuals
    # model = ols('measurement ~ method', data=aggregated_data).fit()
    # aggregated_data['predicted'] = model.predict(aggregated_data)
    # aggregated_data['residual'] = aggregated_data['measurement'] - aggregated_data['predicted']

    # Perform specific pairwise t-tests between baselines and specific techniques if ANOVA is significant
    # results_df = None
    if rm_anova.anova_table['Pr > F']['method'] < 0.05:
        # print("Significant differences found. Performing specific post-hoc comparisons.")

        # Pairwise comparisons between baseline methods and specific techniques
        baseline_methods = [m for m in response_names if m not in specific_techniques and m in aggregated_data.method.unique()]
        comparisons = []
        p_values = []

        for baseline in baseline_methods:
            for technique in specific_techniques:
                baseline_data = np.array(aggregated_data[aggregated_data['method'] == baseline]['measurement'], dtype='float32')
                technique_data = np.array(aggregated_data[aggregated_data['method'] == technique]['measurement'], dtype='float32')

                # Paired t-test for dependent samples
                if len(baseline_data) == len(technique_data):
                    t_stat, p_value = ttest_rel(technique_data, baseline_data, alternative='less' if metric.upper() != 'R2' else 'greater')
                    # t_stat, p_value = ttest_ind(technique_data, baseline_data, alternative='less' if metric.upper() != 'R2' else 'greater')
                    # do wilcoxon test
                    # w_stat, p_value = wilcoxon(technique_data, baseline_data)
                    mean_diff = technique_data.mean() - baseline_data.mean()
                    comparisons.append((technique, baseline, mean_diff))
                    p_values.append(p_value)
                else:
                    print(f"Cannot perform paired t-test for {baseline} vs {technique} due to unequal sample sizes.")

        # Adjust p-values using FDR-BH correction
        adjusted_p_values = multipletests(p_values, method='fdr_bh')[1]

        # Create a DataFrame with results
        multicomp_df = pd.DataFrame(comparisons, columns=['Group1', 'Group2', 'MeanDiff'])
        multicomp_df['p-value'] = p_values
        multicomp_df['p-adj'] = adjusted_p_values
        multicomp_df['Reject Null'] = multicomp_df['p-adj'] < 0.05

    return rm_anova, multicomp_df





def strategy_comparison_plot(df, metric='mse', response_names=None, ax=None, plottype='bar', 
                             ylim=None, dosig=True, hue=None, sigstyle='star', fontsize=13, legend_title=None,
                             compare_strategies=['Generator 3 Rescaled', 'Grad'], hue_order=None,
                             make_previous_region=False, normalize=False):
    if ax is None:
        ax = plt.gca()
    if response_names is None:
        response_names = {k: k for k in df['name'].unique()}
    original_response_names = response_names.copy()
    
    # Prepare data for plotting
    cols = ['name', metric + '_values', 'OOD'] if 'OOD' in df.columns else ['name', metric + '_values']
    if hue is not None and hue in df.columns and hue not in cols:
        cols.append(hue)
        
    df_plot = df[df['name'].isin(response_names.keys())][cols].copy()
    df_plot = df_plot.explode(metric + '_values')
    
    # Random and zero response should not be plotted as a bar, but as a ceiling line
    df_random = df_plot[df_plot['name'] == 'Random'].copy()
    df_previous = df_plot[df_plot['name'] == 'Previous'].copy()
    df_previous.rename(columns={metric + '_values': metric}, inplace=True)
    if make_previous_region:
        df_plot = df_plot[~df_plot['name'].isin(['Previous'])]
        response_names = {k: v for k, v in response_names.items() if k not in ['Previous']}
    df_zero = df_plot[df_plot['name'] == 'Zero'].copy()
    df_plot = df_plot[~df_plot['name'].isin(['Random', 'Zero'])]
    response_names = {k: v for k, v in response_names.items() if k not in ['Random', 'Zero']}
    
    # Order categories according to response_names
    df_plot.rename(columns={metric + '_values': metric}, inplace=True)
    df_anova = df_plot.copy()
    
    df_plot['name'] = pd.Categorical(df_plot['name'], categories=response_names.keys(), ordered=True)
    if plottype == 'bar':
        if len(df_random) > 0:
            # ax.axhline(df_random[metric + '_values'].mean(), color='black', linestyle=':', label='Random', zorder=0)
            # instead of a line, shade a region +- 1 sem
            if not normalize:
                ax.fill_between([-0.75, len(response_names)-0.25], df_random[metric + '_values'].mean() - df_random[metric + '_values'].sem(), 
                                df_random[metric + '_values'].mean() + df_random[metric + '_values'].sem(), 
                                color='lightgray', alpha=0.35, zorder=0, hatch='\\', edgecolor='gray', label='Random')
                ax.text(len(response_names)-0.53, df_random[metric + '_values'].mean(), f"Random", ha='right', va='center', fontsize=fontsize-6)
            mean_rand = df_random[metric + '_values'].mean()
        if len(df_zero) > 0:
            print(df_zero[metric + '_values'].mean())
            ax.axhline(df_zero[metric + '_values'].mean(), color='black', linestyle=':', label='Zero', zorder=0)
            ax.text(len(response_names)-0.53, df_zero[metric + '_values'].mean()*1.04, f"Zero", ha='right', va='center', fontsize=fontsize-6)
        else:
            print('no zero')
        mean_prev = df_previous[metric].mean()
        sem_prev = df_previous[metric].sem()
        if make_previous_region:
            # plot a shaded region corresponding to mean +- sem of previous region
            # actual values are in df_previous[metric+_values]
            plot_mean_prev = mean_prev
            plot_sem_prev = sem_prev
            if normalize:
                if metric.upper() != 'R2':
                    df_previous[metric] = (mean_rand - df_previous[metric]) / (mean_rand)
                else:
                    # if metric is r2, put random at 0 and previous at 1
                    df_previous[metric] = (mean_rand - df_previous[metric]) / (mean_rand-1)
                plot_mean_prev = df_previous[metric].mean()
                plot_sem_prev = df_previous[metric].sem()
            ax.fill_between([-0.75, len(response_names)-0.25], plot_mean_prev - plot_sem_prev, plot_mean_prev + plot_sem_prev, 
                            color='lavender', alpha=0.5, zorder=0, hatch='/', edgecolor='thistle', label=original_response_names['Previous'])
            ax.text(len(response_names)-0.53, plot_mean_prev, original_response_names['Previous'], 
                    ha='right', va='center', fontsize=fontsize-6) #
            
        # if normalize, rescale everything in df_plot such that random is 0 and previous is 1
        # i.e. subtract previous from all values, then divide by rand
        if normalize:
            # if metric.upper() != 'R2':
            #     df_plot[metric] = (df_plot[metric] - mean_prev) / (mean_rand - mean_prev)
            # else:
            #     # if metric is r2, put random at 0 and previous at 1
            #     df_plot[metric] = (df_plot[metric] - mean_rand) / (mean_prev - mean_rand)
            if metric.upper() != 'R2':
                df_plot[metric] = (mean_rand - df_plot[metric]) / (mean_rand)
            else:
                # if metric is r2, put random at 0 and previous at 1
                df_plot[metric] = (mean_rand - df_plot[metric]) / (mean_rand-1)
            

        t = sns.barplot(data=df_plot, x='name', y=metric, ax=ax, errorbar='se', alpha=.95, legend=True if hue is not None else False, 
                    edgecolor='black', hue=hue, hue_order=hue_order, color='skyblue' if hue is None else None)
        if hue is not None:
            sns.move_legend(t, "upper right", title=legend_title, title_fontsize=fontsize-4, fontsize=fontsize-6)
    elif plottype == 'violin':
        # make it plot only half the violin
        split=True if hue is not None else False
        # color = 'lightcoral' if df_plot.OOD.iloc[0] == 'ID' else 'lightpink'
        t = sns.violinplot(data=df_plot, x='name', y=metric, ax=ax, inner='quart',
                       hue=hue, split=split, legend=True if split else False, hue_order=hue_order)
        if hue is not None:
            sns.move_legend(t, "upper left", title=None)
        if len(df_random) > 0:
            ax.axhline(df_random[metric + '_values'].mean(), color='black', linestyle=':', label='Random', zorder=0)
            ax.text(len(response_names)-0.53, df_random[metric + '_values'].mean(), f"Random", ha='right', va='center', fontsize=fontsize-6)
        if len(df_zero) > 0:
            ax.axhline(df_zero[metric + '_values'].mean(), color='black', linestyle=':', label='Zero', zorder=0)
            ax.text(len(response_names)-0.53, df_zero[metric + '_values'].mean()*1.04, f"Zero", ha='right', va='center', fontsize=fontsize-6)
    
    # Set x-tick labels to the response names
    ax.set_xticks([i for i in range(len(response_names))], [v for k,v in response_names.items() if k != 'Random'], rotation=50, fontsize=fontsize+6) 
    ax.set_ylabel(metric.upper() if metric.upper() !='R2' else r"$R^2$", fontsize=fontsize+6)
    # ax.set_xlabel('Stimulation Synthesis Method', fontsize=fontsize+4)
    ax.set_xlabel(None)
    ax.set_xlim(-0.5, len(response_names)-0.5)
    # set yticks to fontsize
    ax.tick_params(axis='both', which='major', labelsize=fontsize)
    ax.spines['top'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    if len(response_names) == 1 or not dosig:
        if ylim is not None:
            ax.set_ylim(ylim)
        return ax
    
    # Prepare for ANOVA and pairwise comparisons
    # compare_strategies = ['Generator 3 Rescaled', 'Grad']
    df_anova = df_anova[df_anova['name'] != 'Previous']
    
    # Assign target_id for each name group
    df_anova['target_id'] = df_anova.groupby('name').cumcount()
    df_anova = df_anova.reset_index(drop=True)
    
    # Run ANOVA and post-hoc tests
    rm_anova, multicomp_df = perform_anova_and_posthoc(df_anova, metric, compare_strategies, response_names.keys())
    # print(multicomp_df)
    
    # If ANOVA is significant and post-hoc comparisons are available, add significance markers
    if multicomp_df is not None:
        nsig = {name: 0 for name in response_names.keys()}
        nsig['nbars'] = 0
        
        # Calculate max height and offset for placing the significance markers
        mean_height = df_plot[metric].mean()
        if hue is None:
            max_height = (df_plot.groupby('name')[metric].mean() + df_plot.groupby('name')[metric].sem()).max()
            min_height = (df_plot.groupby('name')[metric].mean() - df_plot.groupby('name')[metric].sem()).min()
        else:
            # also need to group by hue
            max_height = (df_plot.groupby(['name', hue])[metric].mean() + df_plot.groupby(['name', hue])[metric].sem()).max()
            min_height = (df_plot.groupby(['name', hue])[metric].mean() - df_plot.groupby(['name', hue])[metric].sem()).min()
        bound_height = max_height if mean_height > 0 else min_height
        # Offset between rows of sigstr
        # offset = (max_height - min_height) * 0.075 *(-1 if min_height < 0 else 1)  # for main plots????
        offset = (max_height - min_height) * 0.15 *(-1 if bound_height < 0 else 1)  # for fig 1
        if normalize:
            offset = (max_height - min_height) * 0.085 *(-1 if bound_height < 0 else 1)  # for normalized
        
        # Loop through the comparisons and place sigstr above compare_strategies bars
        # sort multicomp df so that comparisons involving compare_strategies are first
        # sorted so that the last item in compare_strategies has rows first, e.g. 
        # multicompdf rows are reverse ordered according to compare_strategies
        # multicomp_df = multicomp_df.sort_values('Group1', ascending=False)
        for idx, row in multicomp_df.sort_values('Group1', ascending=False).iterrows():
            group1 = row['Group1']
            group2 = row['Group2']
            p_adj = row['p-adj']
            compare_group = group1 if group1 in compare_strategies else group2
            if hue is None:
                bar_height = df_plot[df_plot['name'] == compare_group][metric].mean()
            else:
                # get max of either hue
                bar_height = df_plot[df_plot['name'] == compare_group].groupby(hue)[metric].mean()
                bar_height = bar_height.max() if bar_height.mean() > 0 else bar_height.min()
            
            # If the adjusted p-value is significant, add the significance marker
            if p_adj < 0.05:
                group1_idx = list(response_names.keys()).index(group1)
                group2_idx = list(response_names.keys()).index(group2)
                
                sigstr = '***' if p_adj < 0.001 else '**' if p_adj < 0.01 else '*'
                
                if sigstyle == 'star':
                    # Add sigstr above the compare_strategies bars in a stacked manner
                    if group1 in compare_strategies:
                        xpos = group1_idx
                    elif group2 in compare_strategies:
                        xpos = group2_idx
                    else:
                        continue
                    
                    # Place the sigstr above the bar at increasing heights for each significance test
                    # should be text_y = max_height + nsig[compare_group] * offset, but using the BARS height not max_height
                    text_y = (bar_height +
                            # multiply by negative if mean is negative 
                            df_plot[df_plot['name'] == compare_group][metric].sem() * (1 if bar_height > 0 else -1) +
                            # add an additional if bar is negative to account for text being above the chosen point
                            offset * 1.1 * (0 if bar_height > 0 else 1) + 
                            nsig[compare_group] * offset)
                    ax.text(xpos, text_y, sigstr, ha='center', va='bottom', fontsize=fontsize)#, c=nsig[compare_group] * np.array([0.1, 0.2, 0.3]))
                
                    # Increase nsig to stack the next significance marker slightly higher
                    nsig[compare_group] += 1
                elif sigstyle == 'line':
                    # Add a horizontal line above the two bars with the sigstr above it. Each additional bar should be another offset higher (increment nsig)
                    xpos1, xpos2 = group1_idx, group2_idx
                    height = bound_height + nsig['nbars'] * offset + offset * 0.2
                    # Draw the horizontal line
                    ax.plot([xpos1, xpos2], [height, height], color='black', linewidth=1.5)
                    # add very tiny ticks going down on either side of the line 
                    
                    # Add significance marker above the line
                    text_y = height + offset * (0.1 if bound_height < 0 else -0.16) # for main plots
                    # text_y = (height - offset * .16)*.98# (0.1 if bound_height < 0 else -0.16) # for fig 1
                    
                    ax.text((xpos1 + xpos2) / 2, text_y, sigstr, ha='center', va='bottom', fontsize=fontsize+2)
                    
                    # Increase nsig to stack the next significance marker slightly higher
                    nsig['nbars'] += 1
    return ax




import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio
import os

def plot_neural_activity(activity, annotate=True, ax=None, cmap='viridis', colorbar=True, cbar_label=None, cbar_shrink=0.8,
                         vmin=None, vmax=None, stim_elec=None, symmetric=True, valid=None, annotate_fontsize=9):
    """
    Plot neural activity on a cortivis implant, assuming 1 is in lower right and 96 is in upper left.

    Parameters
    ----------
    activity : array-like
        A 96-element array representing neural activity at each electrode.
    annotate : bool, optional
        Whether to annotate each electrode with its number, by default True.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on, by default None.
    cmap : str or matplotlib.colors.Colormap, optional
        The colormap to use, by default 'viridis'.
    colorbar : bool, optional
        Whether to include a color bar, by default True.
    cbar_label : str, optional
        The label for the color bar, by default None.
    cbar_shrink : float, optional
        The shrink factor for the color bar, by default 0.8.
    vmin : float, optional
        The minimum value for the colormap, by default None.
    vmax : float, optional
        The maximum value for the colormap, by default None.
    stim_elec : int, optional
        The stimulated electrode, by default None.
    symmetric : bool, optional
        Whether to use a symmetric colormap, by default True.
    valid : array-like, optional
        An array listing which electrodes are valid,
        by default None, meaning all are valid.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes object containing the plot.
    """
    if len(activity) != 96:
        raise ValueError("Input array must have 96 elements")
    if valid is None:
        valid = np.arange(1, 97)

    # Define the layout of the 10x10 grid with corners missing
    layout = [
        [88, 78, 68, 58, 48, 38, 28, 18],
        [96, 87, 77, 67, 57, 47, 37, 27, 17, 8],
        [95, 86, 76, 66, 56, 46, 36, 26, 16, 7],
        [94, 85, 75, 65, 55, 45, 35, 25, 15, 6],
        [93, 84, 74, 64, 54, 44, 34, 24, 14, 5],
        [92, 83, 73, 63, 53, 43, 33, 23, 13, 4],
        [91, 82, 72, 62, 52, 42, 32, 22, 12, 3],
        [90, 81, 71, 61, 51, 41, 31, 21, 11, 2],
        [89, 80, 70, 60, 50, 40, 30, 20, 10, 1],
        [79, 69, 59, 49, 39, 29, 19, 9]
    ]
    layout = np.concatenate(layout)
    # the ith element of layout is the index (1 based) of the activity to plot in the ith iteration

    if ax is None:
        fig, ax = plt.subplots()
    if vmin is None:
        if stim_elec is not None:
            vmin = np.min([activity[i] for i in range(96) if i != int(stim_elec) - 1])
        else:
            vmin = np.min(activity)
    if vmax is None:
        if stim_elec is not None:
            vmax = np.max([activity[i] for i in range(96) if i != int(stim_elec) - 1])
        else:
            vmax = np.max(activity)
    if symmetric:
        vmax = max(abs(vmin), abs(vmax))
        vmin = -vmax
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)

    elec_size = .4

    ax.set_xlim(0, 10 + elec_size/2)
    ax.set_ylim(0, 10 + elec_size/2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')

    # Draw each electrode as a square with rounded corners
    idx = 0
    for i in range(10):
        for j in range(10):
            if not (i in [0, 9] and j in [0, 9]):
                electrode_num = layout[idx]
                value = activity[electrode_num - 1]
                color = cmap(norm(value)) if str(electrode_num) != str(stim_elec) else 'yellow'
                rect = patches.FancyBboxPatch(
                    (j + elec_size, 9 - i + elec_size),  # (x, y)
                    elec_size, elec_size,  # width, height
                    boxstyle="round,pad=0.3",
                    linewidth=1,
                    edgecolor='black',
                    facecolor=color
                )
                ax.add_patch(rect)
                if electrode_num not in valid:

                    # ax.plot(
                    #     [j + elec_size, j + elec_size + elec_size],
                    #     [9 - i + elec_size, 9 - i + elec_size + elec_size],
                    #     color='gray', linewidth=1.5, zorder=1, alpha=1
                    # )
                    ax.plot(
                        [j + elec_size, j + elec_size + elec_size],
                        [9 - i + elec_size + elec_size, 9 - i + elec_size],
                        color='gray', linewidth=1.5, zorder=1, alpha=1,
                    )
                if annotate:
                    ax.text(
                        j + 0.6, 9 - i + 0.6,
                        str(electrode_num),
                        va='center', ha='center',
                        fontsize=annotate_fontsize, color='black',
                        # fontweight='bold',
                        zorder=2
                    )
                idx += 1

    # Create color bar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if colorbar:
        # shrink the colorbar to fit the plot
        plt.colorbar(sm, ax=ax, shrink=cbar_shrink, label=cbar_label)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    return ax