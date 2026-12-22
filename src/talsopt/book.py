"""Which stocks may open long or short when the two books have a required size."""

import numpy as np


def book_sides(
    w0,
    alpha,
    Ul,
    Us,
    cap,
    long_size,
    short_size,
    block_long,
    block_short,
    block_add,
    zone_share=None,
):
    """Return (block_long, block_short, exit_names) as boolean arrays.

    A flat stock may open on one side only. Otherwise the optimizer could "fill" both books with
    offsetting positions in the same stock. Held stocks keep their side during a rebalance.
    New shorts go to the lowest-forecast stocks. If per-stock limits leave no room to fill a book,
    the least suitable holdings on the other side are marked to be sold, so that they can be
    opened on the needed side at a later rebalance.
    zone_share: the share of stocks, lowest forecast first, where new shorts may open; None is the
    short book's share of gross exposure (short / (long + short)).
    """
    n = len(w0)
    flat, held_long, held_short = w0 == 0, w0 > 0, w0 < 0
    short_first = np.argsort(alpha, kind="stable")  # lowest forecast first
    grow = np.where(block_add, 0, cap)
    # The most each stock could be worth on either side after this rebalance.
    most_long = np.where(held_long, np.minimum(Ul, w0 + grow), 0)
    most_long = np.where(flat & ~block_long, np.minimum(Ul, cap), most_long)
    most_short = np.where(held_short, np.minimum(Us, -w0 + grow), 0)
    most_short = np.where(flat & ~block_short, np.minimum(Us, cap), most_short)

    new_short = np.zeros(n, dtype=bool)
    exit_names = np.zeros(n, dtype=bool)
    if short_size > 0:
        # Start with the short book's share of gross exposure, taken from the bottom.
        share = short_size / (long_size + short_size) if zone_share is None else zone_share
        zone = round(n * share)
        room = most_short[held_short].sum()
        long_room = most_long[held_long | flat].sum()
        for rank, i in enumerate(short_first):
            # Past that share, stop at twice the room the short book needs, or at the median
            # stock if the book already fits.
            if rank >= zone and (room >= 2 * short_size or (rank >= n // 2 and room >= short_size)):
                break
            if not flat[i] or block_short[i]:
                continue
            spare = long_room - most_long[i]
            # When stocks are scarce, share the room between the books in proportion to their
            # size, and never leave the long book unable to carry the net exposure.
            net_need = long_size - short_size + min(short_size, room + most_short[i])
            if room / short_size >= spare / long_size or spare < net_need:
                continue
            new_short[i] = True
            room += most_short[i]
            long_room = spare
        # Still short of room: sell the weakest long holdings, to be shorted next time.
        if room < short_size:
            for i in short_first:
                if room >= 1.25 * short_size:
                    break
                if held_long[i] and not block_short[i]:
                    exit_names[i] = True
                    room += min(Us[i], cap[i])

    # The same rule for the long book, which is rarely short of room.
    room = most_long[held_long | (flat & ~new_short)].sum()
    if room < long_size:
        for i in short_first[::-1]:
            if room >= 1.25 * long_size:
                break
            if held_short[i] and not block_long[i]:
                exit_names[i] = True
                room += min(Ul[i], cap[i])

    return block_long | new_short, block_short | (flat & ~new_short), exit_names
