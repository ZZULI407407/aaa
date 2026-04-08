import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [8, 8]

from lib.test.analysis.plot_results import print_results
from lib.test.evaluation import get_dataset, trackerlist

trackers = []
# dataset_name = 'lasot_extension_subset'
# dataset_name = 'tnl2k'
# dataset_name = 'lasot'
dataset_name = 'otb'

"""Ocean"""
# trackers.extend(trackerlist(name='Ocean', parameter_name='tnl2k', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ocean'))

"""SimTrack"""
# trackers.extend(trackerlist(name='SimTrack', parameter_name='tnl2k', dataset_name=dataset_name,
#                             run_ids=None, display_name='SimTrack'))
# """SwinTrack"""
# trackers.extend(trackerlist(name='SwinTrack', parameter_name='tnl2k', dataset_name=dataset_name,
#                             run_ids=None, display_name='SwinTrack'))

# trackers.extend(trackerlist(name='stark_st', parameter_name='baseline', dataset_name=dataset_name,
#                             run_ids=None, display_name='STARK-ST50'))
# trackers.extend(trackerlist(name='stark_st', parameter_name='baseline_R101', dataset_name=dataset_name,
#                             run_ids=None, display_name='STARK-ST101'))
"""TransT"""
# trackers.extend(trackerlist(name='TransT_N2', parameter_name=None, dataset_name=None,
#                             run_ids=None, display_name='TransT_N2', result_only=True))
# trackers.extend(trackerlist(name='TransT_N4', parameter_name=None, dataset_name=None,
#                             run_ids=None, display_name='TransT_N4', result_only=True))
"""pytracking"""
# trackers.extend(trackerlist('atom', 'default', None, range(0,5), 'ATOM'))
# trackers.extend(trackerlist('dimp', 'dimp18', None, range(0,5), 'DiMP18'))
# trackers.extend(trackerlist('dimp', 'dimp50', None, range(0,5), 'DiMP50'))
# trackers.extend(trackerlist('dimp', 'prdimp18', None, range(0,5), 'PrDiMP18'))
# trackers.extend(trackerlist('dimp', 'prdimp50', None, range(0,5), 'PrDiMP50'))
"""citetrack"""
# trackers.extend(trackerlist(name='citetrack', parameter_name='LATrack_L', dataset_name=dataset_name,
#                             run_ids=None, display_name='LATrack_L35'))

# trackers.extend(trackerlist(name='ours', parameter_name='lasot_240', dataset_name=dataset_name,
#                             run_ids=None, display_name='ours1'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_280', dataset_name=dataset_name,
#                             run_ids=None, display_name='ours2'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_300', dataset_name=dataset_name,
#                             run_ids=None, display_name='ours3'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_3times', dataset_name=dataset_name,
#                             run_ids=None, display_name='ours3'))

# trackers.extend(trackerlist(name='citetrack', parameter_name='con5', dataset_name=dataset_name,
#                             run_ids=None, display_name='CiteTracker256_con5'))

"""ours"""
trackers.extend(trackerlist(name='citetrack', parameter_name='LATrack_L', dataset_name=dataset_name,
                            run_ids=None, display_name='Ours'))
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_3times', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ours'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_240', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ours2'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_280', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ours3'))
#
# trackers.extend(trackerlist(name='ours', parameter_name='lasot_300', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ours4'))
# trackers.extend(trackerlist(name='ours', parameter_name='3times_tnl2k', dataset_name=dataset_name,
#                             run_ids=None, display_name='Ours'))


dataset = get_dataset(dataset_name)
# dataset = get_dataset('otb', 'nfs', 'uav', 'tc128ce')
# plot_results(trackers, dataset, 'OTB2015', merge_results=True, plot_types=('success', 'norm_prec'),
#              skip_missing_seq=False, force_evaluation=True, plot_bin_gap=0.05)
print_results(trackers, dataset, dataset_name, merge_results=True, plot_types=('success', 'norm_prec', 'prec'))
# print_per_sequence_results(trackers, dataset, dataset_name, merge_results=True, plot_types=('success', 'norm_prec', 'prec'))
# print_results(trackers, dataset, 'UNO', merge_results=True, plot_types=('success', 'prec'))

# tnl2k          | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# odtest503      | 59.74      | 68.09      | 51.33      | 61.05        | 75.58             |

# tnl2k           | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# lgtrack150      | 60.09      | 68.83      | 54.26      | 62.91        | 76.33             |

# otb            | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# odtest503      | 68.57      | 85.45      | 51.54      | 90.76        | 84.57             |
# otb              | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# LATrackB_T5      | 65.54      | 80.70      | 47.82      | 87.29        | 81.44             |


# lasot          | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# odtest503      | 71.71      | 83.51      | 71.56      | 78.39        | 81.22             |

# lasot             | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# latrackB_token      | 72.51      | 84.37      | 72.75      | 79.88        | 82.23             |

# lasot_extension_subset      | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# LATrackB_token              | 50.02      | 58.16      | 46.75      | 56.96        | 60.64             |
#
# lasot           | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# lgtrack150      | 72.99      | 84.61      | 73.97      | 80.72        | 82.91             |

# lasot_extension_subset      | AUC        | OP50       | OP75       | Precision    | Norm Precision    |
# lgtrack150                  | 50.17      | 58.05      | 47.56      | 57.09        | 60.49             |