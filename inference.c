#define _POSIX_C_SOURCE 199309L // 确保 clock_gettime 可用
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>   // 必须包含，用于计时
#include "mtnn_api.h"

// 错误处理宏
#define ONERROR(status, msg) \
do { \
    if ((status) != MTNN_SUCC) { \
        printf("Error: %s (code: %d)\n", msg, status); \
        goto error_exit; \
    } \
} while(0)

// 从文件加载模型
static unsigned char* load_model(const char* filename, size_t* model_size) {
    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        printf("Open file %s failed: %s.\n", filename, strerror(errno));
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    *model_size = ftell(fp);
    rewind(fp);
    
    unsigned char* data = (unsigned char*)malloc(*model_size);
    if (!data) {
        printf("Memory allocation failed for model data.\n");
        fclose(fp);
        return NULL;
    }
    
    if (fread(data, 1, *model_size, fp) != *model_size) {
        printf("Read model file failed: %s.\n", strerror(errno));
        free(data);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    printf("Model loaded successfully. Size: %zu bytes\n", *model_size);
    return data;
}

// 模拟加载输入数据
static int load_dummy_input(float** input_data, int* input_size) {
    *input_size = 1 * 3 * 224 * 224; // 假设模型输入尺寸
    *input_data = (float*)malloc(*input_size * sizeof(float));
    if (!*input_data) return -1;
    
    for (int i = 0; i < *input_size; i++) {
        (*input_data)[i] = 1.0f; // 填充 dummy 数据
    }
    return 0;
}

// 获取张量基本信息
static void print_tensor_info(const char* name, const mtnn_tensor_mem* tensor) {
    printf("%s info:\n", name);
    printf("  Logical address: %p\n", tensor->logical_addr);
    // physical_addr 是 uint64_t，使用 %lx 打印
    printf("  Physical address: 0x%lx\n", (unsigned long)tensor->physical_addr);
    // size 是 uint32_t，使用 %u 打印
    printf("  Size: %u bytes\n", tensor->size);
    
    /* 注意：报错显示 mtnn_tensor_mem 不含 dim, shape, data_type。
       在当前版本 SDK 中，这些属于 mtnn_tensor_attr，
       如需获取需调用 mtnn_get(..., MTNN_GET_TENSOR_ATTR, ...)。
       为保证编译通过，此处不再尝试打印不存在的成员。
    */
}

// 保存输出结果
static void save_output_to_file(const char* filename, const float* data, size_t size) {
    FILE* fp = fopen(filename, "wb");
    if (!fp) return;
    fwrite(data, sizeof(float), size, fp);
    fclose(fp);
    printf("Output saved to %s\n", filename);
}

int main(int argc, char* argv[]) {
    // 请根据实际路径修改
    const char* model_path = "/home/dev/demo1/output/result/onnx/cnn_model_int8/cnn_model.mtnn";
    const char* output_file_path = "./inference_result";
    
    unsigned char* model_data = NULL;
    size_t model_data_size = 0;
    mtnn_mgr network_mgr = 0; // mtnn_mgr 是 uint64_t，初始化为 0
    mtnn_input_output_num io_num = {0};
    mtnn_tensor_mem* inputs_mem = NULL;
    mtnn_tensor_mem* outputs_mem = NULL;
    float* input_data = NULL;
    int input_size = 0;
    int status = MTNN_ERR_FAIL;
    
    printf("=== MTNN Inference Program ===\n");

    // 1. 读入模型
    model_data = load_model(model_path, &model_data_size);
    if (!model_data) return -1;

    // 2. 初始化上下文
    mtnn_work_mode_t work_mode = {0};
    work_mode.init_flag = MTNN_FLAG_COLLECT_PERF_MASK; 
    work_mode.e_npu_mode = NPU_MODE_SEPARATE;
    work_mode.n_npu_device = 0;

    status = mtnn_init(&network_mgr, (void*)model_data, model_data_size, &work_mode);
    ONERROR(status, "mtnn_init failed.");

    // 3. 获取输入/输出数量
    status = mtnn_get(network_mgr, MTNN_GET_IN_OUT_NUM, &io_num, sizeof(io_num));
    ONERROR(status, "mtnn_get MTNN_GET_IN_OUT_NUM failed.");
    
    inputs_mem = (mtnn_tensor_mem*)calloc(io_num.n_input, sizeof(mtnn_tensor_mem));
    outputs_mem = (mtnn_tensor_mem*)calloc(io_num.n_output, sizeof(mtnn_tensor_mem));

    // 4. 获取输入 buffer 地址
    status = mtnn_inputs_get(network_mgr, io_num.n_input, inputs_mem);
    ONERROR(status, "mtnn_inputs_get failed.");
    
    for (int i = 0; i < io_num.n_input; i++) {
        print_tensor_info("Input Tensor", &inputs_mem[i]);
    }

    // 5. 填充数据
    load_dummy_input(&input_data, &input_size);
    
    // 确保不越界，size 单位是字节
    size_t copy_size = (input_size * sizeof(float) < inputs_mem[0].size) ? 
                       (size_t)input_size * sizeof(float) : (size_t)inputs_mem[0].size;
    
    memcpy(inputs_mem[0].logical_addr, input_data, copy_size);

    // 6. 使输入生效
    status = mtnn_inputs_set(network_mgr, io_num.n_input, NULL);
    ONERROR(status, "mtnn_inputs_set failed.");

    // 7. 推理
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    
    status = mtnn_inference(network_mgr, NULL);
    ONERROR(status, "mtnn_inference failed.");
    
    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Inference Time: %.4f seconds\n", elapsed);

    // 8. 获取输出
    status = mtnn_outputs_get(network_mgr, io_num.n_output, outputs_mem);
    ONERROR(status, "mtnn_outputs_get failed.");

    // 9. 处理输出（假设输出也是 float 类型）
    for (int i = 0; i < io_num.n_output; i++) {
        float* out_ptr = (float*)outputs_mem[i].logical_addr;
        printf("Output %d first element: %.4f\n", i, out_ptr[0]);
        
        char fname[256];
        snprintf(fname, sizeof(fname), "%s_%d.bin", output_file_path, i);
        save_output_to_file(fname, out_ptr, outputs_mem[i].size / sizeof(float));
    }

    // 10. 性能统计
    if (work_mode.init_flag & MTNN_FLAG_COLLECT_PERF_MASK) {
        mtnn_perf_run perf_info = {0}; // 修正结构体名称
        status = mtnn_get(network_mgr, MTNN_GET_PERF_RUN, &perf_info, sizeof(perf_info));
        if (status == MTNN_SUCC) {
            printf("NPU Task successful. (Perf info retrieved)\n");
        }
    }

    status = MTNN_SUCC;

error_exit:
    if (input_data) free(input_data);
    if (inputs_mem) free(inputs_mem);
    if (outputs_mem) free(outputs_mem);
    if (network_mgr) mtnn_destroy(network_mgr);
    if (model_data) free(model_data);
    return (status == MTNN_SUCC) ? 0 : -1;
}