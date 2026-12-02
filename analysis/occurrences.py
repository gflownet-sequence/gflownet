if __name__ == '__main__':
    # show the number of times the pattern occurs per string
    # in one csv vs. the other csv
    import pandas as pd
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--append_csv', type=str, default=None, help='Path to the evaluation CSV file')
    parser.add_argument('--bidirectional_csv', type=str, default=None, help='Path to another evaluation CSV file to compare against')
    parser.add_argument('--pattern', type=str, default='BAD', help='Pattern to search for in the sequences')
    parser.add_argument('--output_dir', type=str, default='analysis_output', help='Directory to save analysis results')
    args = parser.parse_args()
    
    eval_df = pd.read_csv(args.append_csv)
    eval_df['readable'] = eval_df['readable'].str.replace(" ", "")
    eval_df['pattern_count'] = eval_df['readable'].apply(lambda x: args.pattern in x)

    compare_eval_df = pd.read_csv(args.bidirectional_csv)
    compare_eval_df['readable'] = compare_eval_df['readable'].str.replace(" ", "")
    compare_eval_df['pattern_count'] = compare_eval_df['readable'].apply(lambda x: args.pattern in x)
    import os

    os.makedirs(args.output_dir, exist_ok=True)

    # now let's plot the two as a bar chart
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.bar(['Append csv', 'Bidirectional CSV'], [eval_df['pattern_count'].sum(), compare_eval_df['pattern_count'].sum()], color=['blue', 'orange'])
    plt.ylabel('Number of Occurrences of Pattern')
    plt.title(f'Occurrences of Pattern "{args.pattern}" in Sequences')
    plt.savefig(f'{args.output_dir}/pattern_occurrences.png')
