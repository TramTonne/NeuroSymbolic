import os

import logging
import time
import numpy as np
import torch
from torch import nn
from enum import Enum, auto
from pathlib import Path

import gc

import faiss
import faiss.contrib.torch_utils

logger = logging.getLogger(__name__)
logger.setLevel(20)

class DIST(Enum):
    l2 = auto()
    dot = auto()

    @staticmethod
    def from_string(s):
        try:
            return DIST[s.lower()]
        except KeyError:
            raise ValueError()


class KEY_TYPE(Enum):
    last_ffn_input = auto()
    last_ffn_output = auto()

    @staticmethod
    def from_string(s):
        try:
            return KEY_TYPE[s.lower()]
        except KeyError:
            raise ValueError()
# Main class for applying kNN-LM during inference
class KNNWrapper(object):
    def __init__(self, dstore_size, dstore_damb, dstore_dir, dimension, 
            knn_sim_func=None, knn_keytype=None,
            no_load_keys=False, move_dstore_to_mem=False, knn_gpu=True,
            recompute_dists = False,
            k=512, t=10, lmbda1=0.25, knn_temp=1.0, probe=32):
        self.dstore_size = dstore_size
        self.dstore_damb = dstore_damb
        self.dstore_dir = dstore_dir
        self.dimension = dimension # hidden state (context) vector dimension
        self.lmbda1 = lmbda1
        self.k = k
        self.t = t
        self.knn_temperature = knn_temp
        self.probe = probe
        self.knn_sim_func = DIST.l2 if knn_sim_func is None else knn_sim_func
        self.knn_keytype = KEY_TYPE.last_ffn_input if knn_keytype is None else knn_keytype
        self.no_load_keys = no_load_keys
        self.recompute_dists = recompute_dists
        self.move_dstore_to_mem = move_dstore_to_mem
        self.knn_gpu = knn_gpu and torch.cuda.is_available() and torch.cuda.device_count() > 0

        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.prompt_input_ids = None

        self.keys = None
        self.values = None
        self.prompt_attention_mask = None
        self.model = None
        self.vocab_size = None
        self.activation_capturer = None
        self.is_encoder_decoder = None
        self.hook_handles = []

        self.curr_tokens = 0
        self.unique = False

        dist_type_to_dist_func = {
            DIST.l2: KNNWrapper.l2,
            DIST.dot: KNNWrapper.dotprod,
        }
        self.dist_func = dist_type_to_dist_func[knn_sim_func] # l2 or dot product function

    def cleanup_dstore(self):
        # logger.info(f'cleanup previous dstores')
        for attr in ['keys', 'vals']:
            if hasattr(self, attr):
                delattr(self, attr)

        torch.cuda.empty_cache()
        gc.collect()
    '''
    1. Loads existing FAISS index from disk
    2. Loads keys/values files
    3. Sets up self.index, self.keys, self.vals
    4. Registers forward hooks for kNN lookup during inference
    '''
    def setup_faiss(self):
        if not self.dstore_dir:
            raise ValueError('Cannot build a datastore without the data.')

        self.cleanup_dstore()

        start = time.time()
        # Load the faiss index from disk 
        index_name = get_index_path(self.dstore_dir, self.model.config.model_type, self.dstore_size, self.dimension, self.dstore_damb) 
        cpu_index = faiss.read_index(index_name, faiss.IO_FLAG_ONDISK_SAME_DIR)
        logger.info(f'Reading datastore took {time.time() - start} s')
        cpu_index.nprobe = self.probe
        
        # OLD VERSION (can crash with cuBLAS errors on some FAISS builds):
        # if self.knn_gpu:
        #     start = time.time()
        #     co = faiss.GpuClonerOptions()
        #     co.useFloat16 = True
        #     logger.info(f'Moving to GPU')
        #     gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co)
        #     logger.info(f'Moving index to GPU took {time.time() - start} s')
        # else:
        #     gpu_index = cpu_index

        # NEW VERSION (robust: try GPU with float32, fall back to CPU on error)
        # gpu_index = cpu_index
        # if self.knn_gpu:
        #     try:
        #         start = time.time()
        #         co = faiss.GpuClonerOptions()
        #         co.useFloat16 = False  # Use float32 for stability (avoids cuBLAS issues)
        #         logger.info(f'Attempting to move index to GPU (float32)...')
        #         gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co)
        #         logger.info(f'Successfully moved index to GPU (float32) in {time.time() - start:.2f}s')
        #     except Exception as e:
        #         logger.warning(f'Failed to move index to GPU (float32), falling back to CPU: {e}')
        #         gpu_index = cpu_index
        if self.knn_gpu:
            try:
                start = time.time()
                co = faiss.GpuClonerOptions()
                co.useFloat16 = False  # Keep index data in float32
                co.useFloat16LookupTables = True  # Use float16 for lookup tables (saves shared memory)
                logger.info(f'Attempting to move index to GPU (float32 with float16 lookup tables)...')
                gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co)
                logger.info(f'✓ Successfully moved index to GPU (float32 with float16 lookup tables) in {time.time() - start:.2f}s')
                # NEW: Print detailed index statistics
                logger.info(f'=== GPU INDEX STATISTICS ===')
                logger.info(f'Index type: {type(gpu_index).__name__}')
                logger.info(f'Total vectors in GPU index: {gpu_index.ntotal}')
                logger.info(f'Dimension per vector: {gpu_index.d}')
                logger.info(f'Expected vectors: {self.dstore_size}')
                
                # Verify all vectors are loaded
                if gpu_index.ntotal == self.dstore_size:
                    logger.info(f'✓✓ SUCCESS: All {self.dstore_size} vectors loaded on GPU!')
                else:
                    logger.warning(f'⚠ Vector count mismatch: {gpu_index.ntotal} loaded vs {self.dstore_size} expected')
                logger.info(f'============================')
            except Exception as e:
                logger.warning(f'⚠ Failed to move index to GPU with float16 lookup tables: {type(e).__name__}')
                logger.info(f'Retrying without float16 lookup tables...')
                try:
                    # Fallback: try without float16 lookup tables but keep float32
                    co = faiss.GpuClonerOptions()
                    co.useFloat16 = False
                    co.useFloat16LookupTables = False
                    start = time.time()
                    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co)
                    logger.info(f'✓ Successfully moved index to GPU (float32, no float16 lookup) in {time.time() - start:.2f}s')
                except Exception as e2:
                    logger.error(f'✗ Both GPU cloning attempts failed.')
                    logger.error(f'✗ Shared memory insufficient for this index configuration.')
                    logger.error(f'✗ Make sure index was built with code_size=32 (not 64)')
                    logger.error(f'✗ If using --cluster_dstore, the index builder should use reduced code_size automatically.')
                    logger.error(f'✗ Error details: {type(e2).__name__}: {str(e2)[:200]}')
                    raise
        # Diagnostic: log whether index is on GPU or CPU
        index_type = type(gpu_index).__name__
        is_gpu = 'Gpu' in index_type or 'GPU' in index_type
        if is_gpu:
            logger.info(f'FAISS index type: {index_type} (GPU index)')
        else:
            logger.info(f'FAISS index type: {index_type} (CPU index)')

        # make_direct_map() allows calling reconstruct(n), 
        # and reconstructing key vectors given their ids
        # currently, this is implemented only for CPU indexes:
        # https://github.com/facebookresearch/faiss/issues/2181
        if self.dstore_size >= pow(2, 14):
            cpu_index.make_direct_map()
        # load keys (hidden states)
        keys_vals_prefix = get_dstore_path(self.dstore_dir, self.model.config.model_type, self.dstore_size, self.dimension, self.dstore_damb)
        keys = None
        if not self.no_load_keys:
            keys = np.memmap(f'{keys_vals_prefix}_keys.npy', dtype=np.float16, mode='r',
                                  shape=(self.dstore_size, self.dimension))
        #  load value (next token)
        vals = np.memmap(f'{keys_vals_prefix}_vals.npy', dtype=np.int32, mode='r',
                              shape=(self.dstore_size, 1))
        # self.vals = torch.from_numpy(self.vals).to(self.device)

        # If you wish to load all the keys into memory (GPU)
        # CAUTION: Only do this if your RAM can handle it!
        if self.move_dstore_to_mem:
            # logger.info('Loading to memory...')
            start = time.time()

            if not self.no_load_keys:
                del keys
                keys_from_memmap = np.memmap(f'{keys_vals_prefix}_keys.npy', 
                    dtype=np.float16, mode='r', shape=(self.dstore_size, self.dimension))
                self.keys = self.keys_from_memmap[:].astype(np.float16)

            del vals
            vals_from_memmap = np.memmap(f'{keys_vals_prefix}_vals.npy', dtype=np.int32, mode='r', shape=(self.dstore_size, 1))
            vals = torch.from_numpy(vals_from_memmap[:]).long().to(self.device)
            # print(f'vals {vals}')
            del vals_from_memmap
            # logger.info('Loading to memory took {} s'.format(time.time() - start))
        # gpu_id = 0
        # free_mem, total_mem = torch.cuda.mem_get_info(gpu_id)

        # print(f"Free memory: {free_mem / 1024 ** 2:.2f} MB")
        # print(f"Total memory: {total_mem / 1024 ** 2:.2f} MB")
        return cpu_index, gpu_index, keys, vals
    '''
    Detecting which device (GPU) the model is on
    Loading the datastore (keys, values, FAISS index)
    Installing 3 hooks that intercept the forward pass
    Capturing activations and modifying predictions
    '''
    def break_into(self, model):
        logger.info(f'Registering hooks')
        self.model = model
        model.broken_into = True
        # detect which GPU model is on: either Multi-GPU or Single-GPU
        # Fix for missing hf_device_map
        # if hasattr(model, 'hf_device_map') and model.hf_device_map:
        if hasattr(model, 'hf_device_map') and model.hf_device_map and 'lm_head' in model.hf_device_map:
            last_layer_device = model.hf_device_map['lm_head']
            self.device = torch.device('cuda:'+str(last_layer_device) if torch.cuda.is_available() else 'cpu')
        else:
            # Fallback to the device the model is on
            self.device = next(model.parameters()).device
        # encoder-decoder flag
        self.is_encoder_decoder = model.config.is_encoder_decoder
        # last_layer_device = model.hf_device_map['lm_head']
        # self.device = torch.device('cuda:'+str(last_layer_device) if torch.cuda.is_available() else 'cpu')
        # self.reconstruct_index, self.index = self.setup_faiss()
        
        # FIX: Only load index if it exists (don't load during datastore building phase)
        index_path = get_index_path(self.dstore_dir, model.config.model_type, self.dstore_size, self.dimension, self.dstore_damb)
        if os.path.exists(index_path):
            # Index exists - load it for both KNNWrapper and RetomatonWrapper
            logger.info(f'Loading FAISS index from: {index_path}')
            cpu_index, gpu_index, keys, vals = self.setup_faiss() #load index, keys, vals
            logger.info(f'Index loading complete. GPU index type: {type(gpu_index).__name__}')
            self.index = gpu_index  # Set the index attribute
            self.keys = keys       # Set the keys attribute  
            self.vals = vals       # Set the vals attribute
        else:
            # skip index loading (we're building the datastore, not using it yet)
            logger.info(f'Index file not found at {index_path} - skipping index loading (building phase)')
        # self.is_encoder_decoder = model.config.is_encoder_decoder

        # FIRST HOOK: Capture Labels
        # Inject our pre_forward_hook to capture the labels at every forward pass
        self.original_forward_func = model.forward
        model.forward = self.pre_forward_hook
        
        # HOOK 2 - Capture Hidden States
        # Inject our activation_capturer to capture the activations at every forward pass
        # determine which layer to capture based on model and type of keys using model_layer_to_capture
        layer_to_capture_fn, capture_input = KNNWrapper.model_layer_to_capture[model.config.model_type][self.knn_keytype]
        layer_to_capture = layer_to_capture_fn(model)
        # save input/output to layer (in this case is the last FFN input)
        self.activation_capturer = ActivationCapturer(layer_to_capture, capture_input=capture_input)
        # Register the forward hook on that layer
        self.register_hook(layer_to_capture, self.activation_capturer)
        # HOOK 3 - Modify Predictions with kNN
        # Inject our main function after the model's final layer
        final_layer = KNNWrapper.get_model_last_layer(model.config.model_type)(model) #find the output layer (after embedding)
        self.register_hook(final_layer, self.post_forward_hook) # register post_forward_hook on final layer -> output the prediction
        self.vocab_size = final_layer.out_features

    def get_knns(self, queries):
        old_k = 0
        if self.k > self.dstore_size:
            old_k = self.k
            while self.k > self.dstore_size :
                self.k = self.k//2
        if not self.knn_gpu:
            queries = queries.cpu()
        dists, knns = self.index.search(queries, self.k)
        dists, knns = dists.to(self.device), knns.to(self.device)
        if old_k !=0:
            self.k = old_k
        return dists, knns

    def pre_forward_hook(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        self.labels = labels.to(self.device)
        return self.original_forward_func(input_ids=input_ids, labels=labels, attention_mask=attention_mask, **kwargs)
    
    # return model's prediction
    def post_forward_hook(self, module, input, output):
        batch, time_dim, vocab_size = output.shape
        shift = 0 if self.is_encoder_decoder else 1
        lm_logits = output
        lm_logits = torch.nn.functional.log_softmax(lm_logits, dim=-1) # (batch, time, vocab)
        queries = self.activation_capturer.captured # (batch, time, dim)

        if self.labels is None:
            nonpad_mask = torch.cat([
                torch.zeros([batch, time_dim - 1], dtype=torch.bool),
                torch.ones([batch, 1], dtype=torch.bool),
            ], axis=-1).to(self.device)
        else:
            nonpad_mask = torch.cat([
                self.labels[:, shift:] != -100, 
                torch.zeros([self.labels.shape[0], shift], dtype=torch.bool).to(self.device)
            ], axis=-1)

        lm_logits = lm_logits[nonpad_mask]
        queries = queries[nonpad_mask] # (nonpad, dim)

        if self.unique:
            dists, knns = self.get_knns(queries) # (nonpad batch * time, k)
            if self.recompute_dists:
                knns_vecs = torch.from_numpy(self.keys[knns]).to(self.device)
                dists = self.dist_func(queries, knns_vecs) 
            
            neg_dists = -dists
            knn_log_probs, _ = self.knns_to_log_prob(knns, neg_dists)
            
            interpolated_scores = KNNWrapper.interpolate(knn_log_probs, lm_logits, self.lmbda1) # (nonpad, vocab)
            output[nonpad_mask] = interpolated_scores
            return output 
    
        # Only execute generation-specific logic if max_new_tokens is defined
        if not hasattr(self, 'max_new_tokens'):
            return output
        
        if self.curr_tokens == 0:
            self.curr_tokens = self.max_new_tokens

        if self.curr_tokens == self.max_new_tokens:
            self.faiss_objects = []
            self.dstore_size_disamb = []
            for i in range(queries.shape[0]//self.num_beams):
                self.dstore_size, self.dstore_damb = self.dstore_sizes.pop(0)
                self.faiss_objects.append(self.setup_faiss())
                self.dstore_size_disamb.append((self.dstore_size, self.dstore_damb))
            self.curr_tokens -= 1
        else:
            self.curr_tokens -= 1

        unbatch_queries = torch.chunk(queries, queries.shape[0]//self.num_beams)
        knn_log_probs_list = []
        for que, fais_obj, dsa in zip(unbatch_queries, self.faiss_objects, self.dstore_size_disamb):
            self.dstore_size, self.dstore_damb = dsa
            self.index, self.keys, self.vals = fais_obj

            dists, knns = self.get_knns(que) # (nonpad batch * time, k)
            
            if self.recompute_dists:
                knns_vecs = torch.from_numpy(self.keys[knns]).to(self.device)
                dists = self.dist_func(que, knns_vecs) 
        
            neg_dists = -dists
            knn_log_probs, _ = self.knns_to_log_prob(knns, neg_dists)
            knn_log_probs_list.append(knn_log_probs)
        interpolated_scores = KNNWrapper.interpolate(torch.cat(knn_log_probs_list), lm_logits, self.lmbda1) # (nonpad, vocab)
        output[nonpad_mask] = interpolated_scores
        return output 
    
    def knns_to_log_prob(self, knns, neg_dists):
        probs = torch.nn.functional.softmax(neg_dists / self.knn_temperature, dim=-1)
        # Convert CUDA tensor to CPU for numpy indexing
        if torch.is_tensor(knns) and knns.is_cuda:
            knns_cpu = knns.cpu()
        else:
            knns_cpu = knns
        vals_at_knns = self.vals[knns_cpu].squeeze(-1) # (nonpad batch * time, k)
        # Convert back to tensor on the correct device
        if not torch.is_tensor(vals_at_knns):
            vals_at_knns = torch.from_numpy(vals_at_knns).long().to(self.device)  # ✅ .long() ensures int64
        else:
            vals_at_knns = vals_at_knns.long().to(self.device)  # ✅ Convert to int64
        knn_log_probs = torch.full(size=(vals_at_knns.shape[:-1] + (self.vocab_size,)), fill_value=0.0).to(self.device) \
            .scatter_add(dim=-1, index=vals_at_knns, src=probs).log() # (nonpad_batch * time, vocab)
        knn_log_probs = torch.nan_to_num(knn_log_probs, nan=None, neginf=-10000.0)
        return knn_log_probs, vals_at_knns
        
    def register_hook(self, layer, func, pre=False):
        handle = layer.register_forward_pre_hook(func) if pre else layer.register_forward_hook(func)
        self.hook_handles.append(handle)

    def break_out(self):
        logger.info(f'Removing hooks')
        for h in self.hook_handles:
            h.remove()
        if self.model is not None and self.model.broken_into is not None:
            self.model.forward = self.original_forward_func
            self.model.broken_into = None
    
    def get_metrics(self):
        return {}
    
    @staticmethod
    def l2(query, keys):
        # query: (batch*time, dim)
        # keys:  (batch*time, k, dim)
        # returns: (batch*time, k)
        return torch.sum((query.unsqueeze(-2) - keys)**2, dim=-1)

    @staticmethod
    def knn_relevance(query, keys, T):
        # distance = np.linalg.norm(query_embedding - doc_embedding)
        # return np.exp(-distance / T)
        distance = torch.norm(query.unsqueeze(1) - keys, dim = -1)
        return torch.exp(-distance / T)


    @staticmethod
    def dotprod(query, keys):
        # query: (batch, beams, dim)
        # keys:  (batch, 1, time, dim)
        # returns: (batch, beams, time)
        return torch.sum((query.unsqueeze(-2) * keys), dim=-1)


    @staticmethod
    def interpolate(knn_log_probs, lm_log_probs, lmbda1):
        interpolated = torch.logaddexp(
            lm_log_probs + np.log(1 - lmbda1), 
            knn_log_probs + np.log(lmbda1))

        return interpolated

    @staticmethod
    def get_model_last_layer(model_type):
        # works for gpt2, marian, t5. If a model does not have an ".lm_head" layer, 
        # add an "if model_type is ..." statement here, and return the output embedding layer
        return lambda model: model.lm_head

    @staticmethod
    def get_model_embedding_layer(model_type):
        if model_type.startswith('gpt2'):
            return lambda model: model.transformer.wte

    # For every model name and key type, returns a lambda that returns the relevant layer in the model, 
    # and whether the input of that layer should be captured (True) or the output (False)
    model_layer_to_capture = {
        'gemma3_text' : {
            KEY_TYPE.last_ffn_input: (lambda model: model.model.layers[-1].mlp, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.model.layers[-1], False), 
        },
        'llama': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.layers[-1].mlp, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.layers[-1], False), 
        },
        'bart': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.decoder.layers[-1].fc1, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.decoder.layers[-1], False),
        },
        'gpt_oss': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.h[-1].mlp, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.h[-1], False),
        },
        'gpt2': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.h[-1].mlp, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.h[-1], False),
        },
        'marian': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.decoder.layers[-1].fc1, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.decoder.layers[-1], False),
        },
        't5': {
            KEY_TYPE.last_ffn_input: (lambda model: model.base_model.decoder.block[-1].layer[2].DenseReluDense, True),
            KEY_TYPE.last_ffn_output: (lambda model: model.base_model.decoder.block[-1].layer[2], False),
        }
}
    
'''
build the datastore during training
'''
class KNNSaver(object):
    def __init__(self, dstore_size, dstore_damb, dstore_dir, dimension, knn_keytype=None):
        self.dstore_size = dstore_size
        self.dstore_damb = dstore_damb
        self.dstore_dir = dstore_dir
        self.dimension = dimension
        self.knn_keytype = KEY_TYPE.last_ffn_input if knn_keytype is None else knn_keytype
        
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = None
        self.activation_capturer = None
        self.is_encoder_decoder = None
        self.dstore_idx = 0
        self.dstore_keys = None
        self.dstore_vals = None
        self.labels = None
        self.hook_handles = []

        logger.info(f'keytype being saved: {self.knn_keytype}')
        logger.info('Saving fp16')
    '''
    1. Sets up hooks to capture activations during forward pass
    2. Creates empty datastore files (keys.npy, vals.npy)
    3. Registers forward hooks to save embeddings
    '''
    def break_into(self, model):
        logger.info(f'Registering hooks')
        self.model = model
        model.broken_into = True
        # detect the device GPU model is on: either Multi-GPU or Single-GPU
        # Fix for missing hf_device_map
        if hasattr(model, 'hf_device_map') and model.hf_device_map:
            last_layer_device = model.hf_device_map['model.layers.'+str(len(model.base_model.layers)-1)]
            self.device = torch.device('cuda:'+str(last_layer_device) if torch.cuda.is_available() else 'cpu')
        else:
        # Fallback to the device the model is on
            self.device = next(model.parameters()).device
        
        self.is_encoder_decoder = model.config.is_encoder_decoder
        # last_layer_device = model.hf_device_map['model.layers.'+str(len(model.base_model.layers)-1)]
        # self.device = torch.device('cuda:'+str(last_layer_device) if torch.cuda.is_available() else 'cpu')
        
        # Install hook to capture activations
        # Inject our activation_capturer to capture the activations at every forward pass
        layer_to_capture_fn, capture_input = KNNWrapper.model_layer_to_capture[model.config.model_type][self.knn_keytype]
        layer_to_capture = layer_to_capture_fn(model)
        self.activation_capturer = ActivationCapturer(layer_to_capture, capture_input=capture_input)
        self.register_hook(layer_to_capture, self.activation_capturer)

        # Inject our pre_forward_hook to capture the labels at every forward pass
        self.original_forward_func = model.forward
        model.forward = self.pre_forward_hook
        
        # Inject our main function after the model's final layer
        final_layer = KNNWrapper.get_model_last_layer(model.config.model_type)(model)
        self.register_hook(final_layer, self.post_forward_hook) # register post_forward_hook on final layer -> output the prediction

        keys_vals_prefix = get_dstore_path(self.dstore_dir, model.config.model_type, self.dstore_size, self.dimension, self.dstore_damb)
        keys_filename = f'{keys_vals_prefix}_keys.npy'
        vals_filename = f'{keys_vals_prefix}_vals.npy'
        if os.path.exists(keys_filename) and os.path.exists(vals_filename):
            mode = 'r+'  # Fixed: was 'r' (read-only), now 'r+' (read-write) to allow appending to existing datastore
        else:
            mode = 'w+'
            Path(keys_filename).parent.mkdir(parents=True, exist_ok=True)
        
        self.dstore_keys = np.memmap(keys_filename, dtype=np.float16, mode=mode, shape=(self.dstore_size, self.dimension))
        self.dstore_vals = np.memmap(vals_filename, dtype=np.int32, mode=mode, shape=(self.dstore_size, 1))
    # capture labels before forward pass -> labels are needed to save the correct next-token values (during training)
    def pre_forward_hook(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is None:
            raise ValueError('labels must be provided when saving a datastore. Are you using --predict_with_generate by mistake? If so, disable it')
        self.labels = labels.to(self.device)
        return self.original_forward_func(input_ids=input_ids, labels=labels, attention_mask=attention_mask, **kwargs)
    # capture and save the keys/values to the datastore
    def post_forward_hook(self, module, input, output):
        shift = 0 if self.is_encoder_decoder else 1
        # shift label to the right by 1 for the decoder-only models => align key with corresponding value
        captured_keys = self.activation_capturer.captured
        if shift == 1:
            captured_keys = captured_keys[:, :-shift]
        captured_keys = captured_keys.flatten(0, 1) # (batch * time, dim)
        captured_values = self.labels[:, shift:].flatten(0, 1) # (batch * time)
        #  removing padding tokens (-100) -> only save real tokens
        nonpad_mask = captured_values != -100
        keys = captured_keys[nonpad_mask]
        values = captured_values[nonpad_mask]
        # handle size limits
        batch_time_size = keys.shape[0] #the number of more wanted keys to add
        # if shape[0] == args.tokens_per_sample:
        if self.dstore_idx + batch_time_size > self.dstore_size:
            batch_time_size = max(self.dstore_size - self.dstore_idx, 0)
            keys = keys[:batch_time_size]
            values = values[:batch_time_size]
        # save to memmap (memory-mapped file)
        try:
            self.dstore_keys[self.dstore_idx:(batch_time_size + self.dstore_idx)] = keys.cpu().numpy().astype(np.float16) #move tensor from gpu to cpu, convert to numpy, correct dtype, and write to memmap
            self.dstore_vals[self.dstore_idx:(batch_time_size + self.dstore_idx)] = values.unsqueeze(-1).cpu().numpy().astype(np.int32)
        except ValueError as ex:
            logger.error(f'Error saving datastore with mode {self.dstore_keys.mode}, did you try to save an already existing datastore?')
            logger.error(f'Delete the files {self.dstore_keys.filename} and {self.dstore_vals.filename} and try again')
            raise ex
        #  update the number of keys/values saved so far
        self.dstore_idx += batch_time_size
        
        return output

    def register_hook(self, layer, func, pre=False):
        handle = layer.register_forward_pre_hook(func) if pre else layer.register_forward_hook(func)
        self.hook_handles.append(handle)
    
    def break_out(self):
        logger.info(f'Removing hooks')
        for h in self.hook_handles:
            h.remove()
        if self.model is not None and self.model.broken_into is not None:
            self.model.forward = self.original_forward_func
            self.model.broken_into = None
    # build the search index after saving the datastore --> clustering
    def build_index(self, num_keys_to_add_at_a_time=1000000, 
            ncentroids=256, seed=1, code_size=64, probe=32):
        ncentroids = 256
        logger.info('Building index')
        index_name = get_index_path(self.dstore_dir, self.model.config.model_type, self.dstore_size, self.dimension, self.dstore_damb) 
        # print(self.dstore_size, ncentroids)
        while self.dstore_size < ncentroids:
            ncentroids = ncentroids//2
        # logger.info(f'ncentroids: {ncentroids}')
        num_points = 9984

        # for small datastores, use a flat index -> exact search, no training needed
        if self.dstore_size < pow(2,14):
            logger.info(f'ncentroids: {ncentroids}')
            start = 0
            start_time = time.time()
            index = faiss.IndexFlatL2(self.dimension)
            index.add(torch.tensor(self.dstore_keys.astype(np.float32)))
        # for medium and large datastores, use IVF-PQ index (approximate search with compression)
        # large datastore -> use approximate search with compression
        else:
            # Initialize faiss index
            if self.dstore_size > 1000000:
                ncentroids = 2048
                num_points = 100000
            logger.info(f'ncentroids: {ncentroids}')
            
            # OLD VERSION (can fail on GPUs with limited shared memory):
            # quantizer = faiss.IndexFlatL2(self.dimension)
            # index = faiss.IndexIVFPQ(quantizer, self.dimension,
            #     ncentroids, code_size, 8)
            
            # NEW VERSION (GPU-friendly: reduced code_size to fit in shared memory)
            # For GPUs with 49KB shared memory (L40S), reduce code_size from 64 to 32
            # This reduces sub-quantizers and shared memory requirements
            gpu_friendly_code_size = 32  # Reduced from default 64 for GPU compatibility
            logger.info(f'Using code_size={gpu_friendly_code_size} for GPU compatibility (shared memory: 49KB)')
            quantizer = faiss.IndexFlatL2(self.dimension)
            index = faiss.IndexIVFPQ(quantizer, self.dimension,
                ncentroids, gpu_friendly_code_size, 8)
            index.nprobe = probe
            '''
            IVF-PQ search process: search for nearest clusters instead of all keys
            '''
            # train index on random sample
            logger.info('Training Index')
            np.random.seed(seed)
            random_sample = np.random.choice(np.arange(self.dstore_vals.shape[0]), size=[min(num_points, self.dstore_vals.shape[0])], replace=False)
            # print(len(random_sample))
            start = time.time()
            # Faiss does not handle adding keys in fp16 as of writing this.
            index.train(self.dstore_keys[random_sample].astype(np.float32))
            logger.info(f'Training took {time.time() - start} s')
            # add all keys to index, store as IDs -> use IDs to lookup values later when searching
            logger.info('Adding Keys')
            # index = faiss.read_index(f'{index_name}.trained')
            start = 0
            start_time = time.time()
            while start < self.dstore_size:
                end = min(self.dstore_size, start + num_keys_to_add_at_a_time)
                to_add = self.dstore_keys[start:end].copy()
                index.add_with_ids(torch.tensor(to_add.astype(np.float32)), torch.arange(start, end))
                start += num_keys_to_add_at_a_time

                if (start % 1000000) == 0:
                    logger.info(f'Added {start} tokens so far')
                    logger.info(f'Writing Index {start}')
                    faiss.write_index(index, f'{index_name}')

            logger.info(f'Adding total {start} keys')
        logger.info(f'Adding took {time.time() - start_time} s')
        logger.info(f'Writing Index to {index_name}')
        start = time.time()
        # Write the trained index to disk
        faiss.write_index(index, f'{index_name}')
        logger.info(f'Writing index took {time.time() - start} s')
        
    def get_metrics(self):
        return {}
# Captures layer activations (context) during forward pass
# capture 2048-dim hidden states from last FFN input (or output)
class ActivationCapturer(nn.Module):
    def __init__(self, layer, capture_input=False):
        super().__init__()
        self.layer = layer
        self.capture_input = capture_input

        self.captured = None

    
    def forward(self, module, input, output):
        if self.capture_input:
            self.captured = input[0].detach()
        else:
            self.captured = output.detach()


def get_dstore_path(dstore_dir, model_type, dstore_size, dimension, dstore_damb):
    if dstore_damb is None:
        return f'{dstore_dir}/dstore_{model_type}_{dstore_size}_{dimension}'
    else:
        return f'{dstore_dir}/dstore_{model_type}_{dstore_size}_{dimension}_{dstore_damb}'

def get_index_path(dstore_dir, model_type, dstore_size, dimension, dstore_damb):
    if dstore_damb is None:
        return f'{dstore_dir}/index_{model_type}_{dstore_size}_{dimension}.indexed'
    else:
        return f'{dstore_dir}/index_{model_type}_{dstore_size}_{dimension}_{dstore_damb}.indexed'