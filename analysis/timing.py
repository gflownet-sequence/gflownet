if __name__ == '__main__':
    # show the timing graph of the different runs
    bidirectional_data = [
        (5, 23 * 60 + 27),
        (9, 39 * 60 + 15),
        (13, 56 * 60 + 49),
        (17, 1 * 60 * 60 + 12 * 60 + 14)
    ]

    append_right_data = [
        (5, 17 * 60 + 41),
        (9, 38 * 60 + 11),
        (13, 41 * 60 + 8),
        (17, 53 * 60 + 52)
    ]

    # now let's plot them together on the same line graph
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot([x[0] for x in bidirectional_data], [x[1] for x in bidirectional_data], marker='o', label='Bidirectional')
    plt.plot([x[0] for x in append_right_data], [x[1] for x in append_right_data], marker='o', label='Append Right')
    plt.xlabel('Sequence Length')
    plt.ylabel('Time (seconds)')
    plt.title('Timing Comparison: Bidirectional vs Append Right')
    plt.legend()
    plt.grid()
    plt.savefig('timing_comparison.png')
