import numpy as np
import torch
from tools import evaluate_vcm, evaluate_vcm_bidirectional, MODALITY_, evaluate_bupt
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def reshape_video_frames(x1,seq_len=6):
    b, c, h, w = x1.size()
    x1 = x1.view(int(b * seq_len), int(c / seq_len), h, w)
    return x1


def evaluate_vcm_features(query_feat, gallery_feat, q_pids, g_pids, q_camids, g_camids):
    """Keep baseline dot-product and transpose evaluation in one testable helper."""
    return evaluate_vcm_bidirectional(query_feat, gallery_feat, q_pids, g_pids, q_camids, g_camids)


def test_vcm(base, loader):
    base.set_eval()
    print('Extracting Query Feature...')
    ptr = 0
    q_pids = []
    q_camids = []

    query_loader = loader.query_loader
    query_feat = np.zeros((loader.samples.num_query_tracklets, 1536))

    with torch.no_grad():
        for batch_idx, (input, label,c_label) in enumerate(query_loader):
            batch_num = input.size(0)
            q_pids.extend(label)
            q_camids.extend(c_label)
            input = input.to(base.device)
            input = reshape_video_frames(input, base.sequence_length)


            feat = base.model(x1=input)
            query = feat

            query_feat[ptr:ptr + batch_num, :] = query.detach().cpu().numpy()
            ptr = ptr + batch_num
        q_pids = np.asarray(q_pids)
        q_camids = np.asarray(q_camids)

    save_dir = getattr(base, "save_dir", os.path.join(base.output_path, "features"))
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "vcm_query_pids.npy"), q_pids)
    np.save(os.path.join(save_dir, "vcm_query_feat.npy"), query_feat)

    print('Extracting Gallery Feature...')

    if loader.dataset == 'vcm':
        g_pids = []
        g_camids = []

        ptr = 0

        gall_loader = loader.gallery_loader
        gall_feat = np.zeros((loader.samples.num_gallery_tracklets, 1536))


        with torch.no_grad():
            for batch_idx, (input, label,c_label) in enumerate(gall_loader):
                batch_num = input.size(0)
                g_pids.extend(label)
                g_camids.extend(c_label)
                input = input.to(base.device)
                input = reshape_video_frames(input, base.sequence_length)
                feat = base.model(x1=input)
                gall = feat

                gall_feat[ptr:ptr + batch_num, :] = gall.detach().cpu().numpy()
                ptr = ptr + batch_num

        g_pids = np.asarray(g_pids)
        g_camids = np.asarray(g_camids)

        np.save(os.path.join(save_dir, "vcm_gall_pids.npy"), g_pids)
        np.save(os.path.join(save_dir, "vcm_gall_feat.npy"), gall_feat)

        all_cmc1, all_mAP1, all_cmc2, all_mAP2 = evaluate_vcm_features(
            query_feat, gall_feat, q_pids, g_pids, q_camids, g_camids
        )


    str1 = print_metrics(
        all_cmc1, all_mAP1,
        prefix='{:<3}->{:<3}:  '.format('IR', 'RGB')
    )

    str2 = print_metrics(
        all_cmc2, all_mAP2,
        prefix='{:<3}->{:<3}:  '.format('RGB', 'IR')
    )
    return all_cmc1, all_mAP1,all_cmc2, all_mAP2, str1,str2


def print_metrics(cmc, ap, prefix=''):
    str = '{}mAP: {:.2%} | Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%} | Rank-20: {:.2%}.'.format(prefix, ap, cmc[0], cmc[4], cmc[9], cmc[19])
    return str

def test_bupt(base, loader, config):
    base.set_eval()
    print('Extracting Query Feature...')
    ptr = 0
    q_pids = []
    q_camids = []
    q_modalitys = []

    query_loader = loader.query_loader
    query_feat = np.zeros((1048, 1536))


    with torch.no_grad():
        for batch_idx, (input, label,c_label,modals) in enumerate(query_loader):
            batch_num = input.size(0)
            q_pids.extend(label)
            q_camids.extend(c_label)
            q_modalitys.extend(modals)
            input = input.to(base.device)
            input = reshape_video_frames(input, base.sequence_length)
            if modals[0]==0:
                feat = base.model(x1=input)
            elif modals[0]==1:
                feat = base.model(x1=input)
            else:
                continue

            query = feat

            query_feat[ptr:ptr + batch_num, :] = query.detach().cpu().numpy()
            ptr = ptr + batch_num
        q_pids = np.asarray(q_pids)
        q_camids = np.asarray(q_camids)
        q_modalitys = np.asarray(q_modalitys)


    save_dir = getattr(base, "save_dir", os.path.join(base.output_path, "features"))
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "bupt_query_pids.npy"), q_pids)
    np.save(os.path.join(save_dir, "bupt_query_feat.npy"), query_feat)

    print('Extracting Gallery Feature...')

    if loader.dataset == 'bupt':
        g_pids = []
        g_camids = []
        g_modalitys = []
        ptr = 0

        gall_loader = loader.gallery_loader
        gall_feat = np.zeros((4790, 1536))


        with torch.no_grad():
            for batch_idx, (input, label,c_label,modals) in enumerate(gall_loader):
                batch_num = input.size(0)
                g_pids.extend(label)
                g_camids.extend(c_label)
                g_modalitys.extend(modals)
                input = input.to(base.device)
                input = reshape_video_frames(input, base.sequence_length)
                if modals[0]==0:
                    feat = base.model(x1=input)
                elif modals[1]==1:
                    feat = base.model(x1=input)
                else:
                    continue
                gall = feat
                gall_feat[ptr:ptr + batch_num, :] = gall.detach().cpu().numpy()
                ptr = ptr + batch_num

        g_pids = np.asarray(g_pids)
        g_camids = np.asarray(g_camids)
        g_modalitys = np.asarray(g_modalitys)

        np.save(os.path.join(save_dir, "bupt_gall_pids.npy"), g_pids)
        np.save(os.path.join(save_dir, "bupt_gall_feat.npy"), gall_feat)

        distmat = np.matmul(query_feat, np.transpose(gall_feat))

        CMC, MAP = [], []
        eval_str = []
        for q_modal in (0, 1):
            for g_modal in (0, 1):
                if q_modal!=g_modal:
                    q_mask = q_modalitys == q_modal
                    g_mask = g_modalitys == g_modal
                    tmp_distance = distmat[q_mask, :][:, g_mask]
                    tmp_qid = q_pids[q_mask]
                    tmp_gid = g_pids[g_mask]
                    tmp_cmc, tmp_ap = evaluate_bupt(-tmp_distance, tmp_qid, tmp_gid, config)
                    CMC.append(tmp_cmc * 100)
                    MAP.append(tmp_ap * 100)

                    str = print_metrics(
                        tmp_cmc, tmp_ap,
                        prefix='{:<3}->{:<3}:  '.format(MODALITY_[q_modal], MODALITY_[g_modal])
                    )
                    eval_str.append(str)

    return CMC, MAP,eval_str
