from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/got10k_lmdb'
    settings.got10k_path = '/data/GOT_10k/test/'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/itb'
    settings.lasot_extension_subset_path = '/data1/LaSOT_Extension'
    settings.lasot_lmdb_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/lasot_lmdb'
    settings.lasot_path = '/data/LaSOT/LaSOTTest'
    settings.network_path = '/data/ysk/PycharmProjects/CiteTracker-main/output/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/nfs'
    settings.otb_path = '/data/OTB2015/'
    settings.prj_dir = '/data/ysk/PycharmProjects/CiteTracker-main'
    settings.result_plot_path = '/data/ysk/PycharmProjects/CiteTracker-main/output/test/result_plots'
    settings.results_path = '/data/ysk/PycharmProjects/CiteTracker-main/output/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/data/ysk/PycharmProjects/CiteTracker-main/output'
    settings.segmentation_path = '/data/ysk/PycharmProjects/CiteTracker-main/output/test/segmentation_results'
    settings.tc128_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/data/TNL2K/test'
    settings.tpl_path = ''
    settings.trackingnet_path = '/data/TrackingNet'
    settings.uav_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/uav'
    settings.vot18_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/vot2018'
    settings.vot22_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/vot2022'
    settings.vot_path = '/data/ysk/PycharmProjects/CiteTracker-main/data/VOT2019'
    settings.youtubevos_dir = ''



    return settings

