import numpy as np
import os

def motif_analysis(seqs, output_dir):
    import logomaker
    import matplotlib.pyplot as plt

    # Build an information-content (bits) matrix directly from strings
    ic_df = logomaker.alignment_to_matrix(seqs, to_type="counts")

    # Plot the motif logo
    logomaker.Logo(ic_df, color_scheme="classic")
    plt.savefig(f'{output_dir}/motif_logo.png')

def mse_analysis(eval_df, best_seqs_df, output_dir):
    # let's plot the MSE distribution
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.hist(eval_df['mse'], bins=50, alpha=0.7, label='All Sequences')
    plt.hist(best_seqs_df['mse'], bins=50, alpha=0.7, label='Best Sequences')
    plt.xlabel('MSE')
    plt.ylabel('Count')
    plt.title('MSE Distribution of Sequences')
    plt.legend()
    plt.savefig(f'{output_dir}/mse_distribution.png')

def comparative_mse_analysis(eval_df1, eval_df2, output_dir, label1, label2):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.hist(eval_df1['mse'], bins=50, alpha=0.7, label=label1)
    plt.hist(eval_df2['mse'], bins=50, alpha=0.7, label=label2)
    plt.xlabel('MSE')
    plt.ylabel('Count')
    plt.title('Comparative MSE Distribution of Sequences')
    plt.legend()
    plt.savefig(f'{output_dir}/comparative_mse_distribution.png')

def mse_boxplot(eval_df, best_seqs_df, output_dir):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 6))
    plt.boxplot([eval_df['mse'], best_seqs_df['mse']], labels=['All Sequences', 'Best Sequences'])
    plt.ylabel('MSE')
    plt.title('MSE Boxplot')
    plt.savefig(f'{output_dir}/mse_boxplot.png')

def comparative_mse_boxplot(eval_df1, eval_df2, output_dir, label1, label2):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 6))
    plt.boxplot([eval_df1['mse'], eval_df2['mse']], labels=[label1, label2])
    plt.ylabel('MSE')
    plt.title('Comparative MSE Boxplot')
    plt.savefig(f'{output_dir}/comparative_mse_boxplot.png')

# there are a few different analyses that we care about and can do
# let's just put them all in here.
if __name__ == '__main__':
    # create an argparser for the different analyses we want to do
    import argparse
    parser = argparse.ArgumentParser()
    
    # analysis flags
    parser.add_argument('--motif', action='store_true', help='Whether to do motif analysis')
    parser.add_argument('--mse', action='store_true', help='Whether to do MSE analysis')

    # important io parameters
    parser.add_argument('--eval_csv', type=str, default=None, help='Path to the evaluation CSV file')
    parser.add_argument('--output_dir', type=str, default='analysis_output', help='Directory to save analysis results')
    
    # add a different eval csv to compare against
    parser.add_argument('--compare_eval_csv', type=str, default=None, help='Path to another evaluation CSV file to compare against')
    
    # choosing best sequences
    # note that the following two should be mutually exclusive!
    parser.add_argument('--mse_threshold', type=float, default=np.inf, help='Threshold for MSE to consider a sequence as good')
    parser.add_argument('--top_k', type=int, default=0, help='Choosing the top k sequences based on MSE')

    args = parser.parse_args()

    # let's read the eval csv
    import pandas as pd
    eval_df = pd.read_csv(args.eval_csv)

    # let's convert all the readable to strip away their spaces
    eval_df['readable'] = eval_df['readable'].str.replace(" ", "")

    eval_df['mse'] = 1.0 / (eval_df['energies'] + 1e-8) # convert back to MSE from 1/MSE

    # then let's get a subset which represents the best sequences
    if args.top_k > 0:
        best_seqs_df = eval_df.nsmallest(n=args.top_k, columns='mse').copy()
    else:
        best_seqs_df = eval_df[eval_df['mse'] <= args.mse_threshold].copy()

    num_best_seqs = len(best_seqs_df)
    output_dir = os.path.join(args.output_dir, f'best_seqs_{num_best_seqs}')

    os.makedirs(output_dir, exist_ok=True)

    if args.motif:
        motif_analysis(best_seqs_df['readable'].tolist(), output_dir)

    if args.mse:
        mse_analysis(eval_df, best_seqs_df, output_dir)
        mse_boxplot(eval_df, best_seqs_df, output_dir)

    if args.compare_eval_csv is not None:
        compare_eval_df = pd.read_csv(args.compare_eval_csv)
        compare_eval_df['readable'] = compare_eval_df['readable'].str.replace(" ", "")
        compare_eval_df['mse'] = 1.0 / (compare_eval_df['energies'] + 1e-8)

        # now we plot their boxplots together
        comparative_mse_boxplot(eval_df, compare_eval_df, output_dir, 'Append right', 'Bidirectional')
        comparative_mse_analysis(eval_df, compare_eval_df, output_dir, 'Append right', 'Bidirectional')
