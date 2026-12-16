#pragma once

// Vulkan executor backend: binds the render graph's logical resources
// (images, buffers, barriers, raster passes) to native Vulkan objects and commands.

#include "render_graph/barrier.h"
#include "render_graph/resource.h"
#include "render_graph/raster.h"
#include "render_graph/submission.h"
#include "vk_barrier_lowering.h"
#include "vk_resource_allocator.h"
#include "vk_resource_lowering.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace render_graph
{
    class vk_graph_executor
    {
    public:
        // --- Public type aliases expected by the render-graph frontend ---
        using image_desc          = render_graph::image_desc;
        using buffer_desc         = render_graph::buffer_desc;
        using native_image_handle = VkImage;
        using native_buffer_handle = VkBuffer;
        using command_context       = VkCommandBuffer;

        using error_callback_t = std::function<void(const char*)>;

        // =====================================================================
        // Lifecycle and error reporting
        // =====================================================================
        ~vk_graph_executor()
        {
            shutdown();
        }

        void shutdown()
        {
            retire_current_resources();
            collect_retired(std::numeric_limits<uint64_t>::max());
        }

        void set_error_callback(error_callback_t cb) { error_callback = std::move(cb); }

        [[nodiscard]] const std::string& get_last_error() const { return last_error; }
        void clear_error() { last_error.clear(); }
        void set_error(std::string message) { report_error(message); }

        // =====================================================================
        // Context configuration
        // =====================================================================
        void set_context(VkPhysicalDevice physical_device_in, VkDevice device_in)
        {
            physical_device = physical_device_in;
            device = device_in;
        }

        void set_context(VkPhysicalDevice physical_device_in,
                         VkDevice device_in,
                         VmaAllocator allocator,
                         vk_queue_family_indices queue_families_in = {},
                         uint32_t frames_in_flight_in = 2)
        {
            physical_device = physical_device_in;
            device = device_in;
            queue_families = queue_families_in;
            frames_in_flight = std::max(uint32_t{1}, frames_in_flight_in);
            allocator_dispatch = make_vma_allocator_dispatch(allocator, device);
        }

        void set_context(VkPhysicalDevice physical_device_in,
                         VkDevice device_in,
                         vk_allocator_dispatch dispatch,
                         vk_queue_family_indices queue_families_in = {},
                         uint32_t frames_in_flight_in = 2)
        {
            physical_device = physical_device_in;
            device = device_in;
            queue_families = queue_families_in;
            frames_in_flight = std::max(uint32_t{1}, frames_in_flight_in);
            allocator_dispatch = std::move(dispatch);
        }

        [[nodiscard]] queue_availability available_queue_classes() const noexcept
        {
            return queue_availability{
                .compute = queue_families.compute != VK_QUEUE_FAMILY_IGNORED && queue_families.compute != queue_families.graphics,
                .copy = queue_families.copy != VK_QUEUE_FAMILY_IGNORED && queue_families.copy != queue_families.graphics,
            };
        }

        // =====================================================================
        // Static helpers and descriptor validation
        // =====================================================================
        static const char* vk_result_to_string(VkResult r) noexcept
        {
            // Switch on int to avoid -Wswitch-enum / exhaustive-enum warnings across Vulkan header versions.
            switch (static_cast<int>(r))
            {
            case static_cast<int>(VK_SUCCESS): return "VK_SUCCESS";
            case static_cast<int>(VK_NOT_READY): return "VK_NOT_READY";
            case static_cast<int>(VK_TIMEOUT): return "VK_TIMEOUT";
            case static_cast<int>(VK_EVENT_SET): return "VK_EVENT_SET";
            case static_cast<int>(VK_EVENT_RESET): return "VK_EVENT_RESET";
            case static_cast<int>(VK_INCOMPLETE): return "VK_INCOMPLETE";
            case static_cast<int>(VK_ERROR_OUT_OF_HOST_MEMORY): return "VK_ERROR_OUT_OF_HOST_MEMORY";
            case static_cast<int>(VK_ERROR_OUT_OF_DEVICE_MEMORY): return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
            case static_cast<int>(VK_ERROR_INITIALIZATION_FAILED): return "VK_ERROR_INITIALIZATION_FAILED";
            case static_cast<int>(VK_ERROR_DEVICE_LOST): return "VK_ERROR_DEVICE_LOST";
            case static_cast<int>(VK_ERROR_MEMORY_MAP_FAILED): return "VK_ERROR_MEMORY_MAP_FAILED";
            case static_cast<int>(VK_ERROR_LAYER_NOT_PRESENT): return "VK_ERROR_LAYER_NOT_PRESENT";
            case static_cast<int>(VK_ERROR_EXTENSION_NOT_PRESENT): return "VK_ERROR_EXTENSION_NOT_PRESENT";
            case static_cast<int>(VK_ERROR_FEATURE_NOT_PRESENT): return "VK_ERROR_FEATURE_NOT_PRESENT";
            case static_cast<int>(VK_ERROR_INCOMPATIBLE_DRIVER): return "VK_ERROR_INCOMPATIBLE_DRIVER";
            case static_cast<int>(VK_ERROR_TOO_MANY_OBJECTS): return "VK_ERROR_TOO_MANY_OBJECTS";
            case static_cast<int>(VK_ERROR_FORMAT_NOT_SUPPORTED): return "VK_ERROR_FORMAT_NOT_SUPPORTED";
            case static_cast<int>(VK_ERROR_FRAGMENTED_POOL): return "VK_ERROR_FRAGMENTED_POOL";
            case static_cast<int>(VK_ERROR_OUT_OF_POOL_MEMORY): return "VK_ERROR_OUT_OF_POOL_MEMORY";
            case static_cast<int>(VK_ERROR_INVALID_EXTERNAL_HANDLE): return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
            case static_cast<int>(VK_ERROR_SURFACE_LOST_KHR): return "VK_ERROR_SURFACE_LOST_KHR";
            case static_cast<int>(VK_ERROR_NATIVE_WINDOW_IN_USE_KHR): return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
            case static_cast<int>(VK_ERROR_OUT_OF_DATE_KHR): return "VK_ERROR_OUT_OF_DATE_KHR";
            case static_cast<int>(VK_ERROR_INCOMPATIBLE_DISPLAY_KHR): return "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR";
            case static_cast<int>(VK_ERROR_VALIDATION_FAILED_EXT): return "VK_ERROR_VALIDATION_FAILED_EXT";
            case static_cast<int>(VK_ERROR_INVALID_SHADER_NV): return "VK_ERROR_INVALID_SHADER_NV";
            default: return "VK_RESULT_UNKNOWN";
            }
        }

        static uint64_t hash_combine(uint64_t seed, uint64_t v) noexcept
        {
            // 64-bit mix (similar to boost::hash_combine)
            seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
            return seed;
        }

        static bool is_compatible_native_image(const VkImageCreateInfo& a, const VkImageCreateInfo& b) noexcept
        {
            return a.flags == b.flags && a.imageType == b.imageType && a.format == b.format &&
                   a.extent.width == b.extent.width && a.extent.height == b.extent.height &&
                   a.extent.depth == b.extent.depth && a.mipLevels == b.mipLevels &&
                   a.arrayLayers == b.arrayLayers && a.samples == b.samples && a.tiling == b.tiling &&
                   a.usage == b.usage && a.sharingMode == b.sharingMode;
        }

        static bool is_compatible_native_buffer(const VkBufferCreateInfo& a, const VkBufferCreateInfo& b) noexcept
        {
            return a.flags == b.flags && a.size == b.size && a.usage == b.usage &&
                   a.sharingMode == b.sharingMode;
        }

        // Capabilities are queried from the bound physical device (falling
        // back to the conservative defaults before set_context runs).
        [[nodiscard]] backend_capabilities capabilities() const noexcept
        {
            backend_capabilities caps;
            if (physical_device == VK_NULL_HANDLE)
            {
                return caps;
            }
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(physical_device, &props);
            caps.max_image_dimension = props.limits.maxImageDimension2D;
            caps.max_samples = props.limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_8_BIT
                                   ? sample_count::x8
                                   : props.limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_4_BIT
                                         ? sample_count::x4
                                         : props.limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_2_BIT
                                               ? sample_count::x2
                                               : sample_count::x1;
            VkFormatProperties format_props;
            vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_D32_SFLOAT, &format_props);
            const auto depth_features = format_props.optimalTilingFeatures;
            caps.supports_depth_sampled =
                (depth_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                (depth_features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
            return caps;
        }

        [[nodiscard]] resource_desc_diagnostic validate_image_desc(const image_desc& desc) const
        {
            if (desc.fmt == format::UNDEFINED || lower_vk_format(desc.fmt) == VK_FORMAT_UNDEFINED)
                return {false, "Vulkan lowering does not support the requested image format"};
            if (desc.extent.width == 0 || desc.extent.height == 0 || desc.extent.depth == 0)
                return {false, "Vulkan image extent components must be non-zero"};
            if (desc.mapping == mapping_policy::persistent && desc.memory == memory_domain::device_local)
                return {false, "persistent mapping requires upload or readback memory"};
            if (desc.memory != memory_domain::device_local &&
                (desc.usage & (image_usage::COLOR_ATTACHMENT | image_usage::DEPTH_STENCIL_ATTACHMENT)) != image_usage::NONE)
                return {false, "Vulkan attachment images require device-local memory"};
            const auto needs_depth_sampled = image_usage::DEPTH_STENCIL_ATTACHMENT | image_usage::SAMPLED;
            if ((desc.usage & needs_depth_sampled) == needs_depth_sampled && !capabilities().supports_depth_sampled)
                return {false, "device cannot sample depth attachment images"};
            if (physical_device != VK_NULL_HANDLE &&
                (desc.fmt == format::R16G16B16A16_SFLOAT || desc.fmt == format::R32_SFLOAT ||
                 desc.fmt == format::R16G16_SFLOAT))
            {
                VkFormatProperties format_props{};
                vkGetPhysicalDeviceFormatProperties(physical_device, lower_vk_format(desc.fmt), &format_props);
                const VkFormatFeatureFlags features = format_props.optimalTilingFeatures;
                if ((desc.usage & image_usage::COLOR_ATTACHMENT) != image_usage::NONE &&
                    (features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) == 0)
                    return {false, "device does not support floating-point format as color attachment"};
                if ((desc.usage & image_usage::SAMPLED) != image_usage::NONE &&
                    (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
                    return {false, "device does not support sampling floating-point format"};
                if (desc.fmt != format::R32_SFLOAT &&
                    (desc.usage & image_usage::SAMPLED) != image_usage::NONE &&
                    (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) == 0)
                    return {false, "device does not support linear filtering on 16-bit floating-point sampled image"};
            }
            return {};
        }

        [[nodiscard]] static resource_desc_diagnostic validate_buffer_desc(const buffer_desc& desc)
        {
            if (desc.size == 0) return {false, "Vulkan buffer size must be non-zero"};
            if (desc.mapping == mapping_policy::persistent && desc.memory == memory_domain::device_local)
                return {false, "persistent mapping requires upload or readback memory"};
            return {};
        }

        // =====================================================================
        // Command emission
        // =====================================================================
        // Lowers one op segment of a kind-split op table (kind fixed by OpTable).
        template <typename OpTable>
        bool emit_barriers(command_context& commands, const OpTable& ops, uint32_t begin, uint32_t length)
        {
            if (commands == VK_NULL_HANDLE)
            {
                report_error("emit_barriers: command buffer is VK_NULL_HANDLE");
                return false;
            }
            // H1：成员 scratch 帧间复用（batch 本有 clear 接口，本意即复用）；
            // 调用顺序执行（每 pass 每帧 2 次），无重入。
            barrier_scratch.clear();
            const bool built = build_vk_barrier_batch(
                ops,
                begin,
                length,
                queue_families,
                [&](image_handle logical) { return get_image(logical); },
                [&](buffer_handle logical) { return get_buffer_range(logical); },
                barrier_scratch);
            if (!built)
            {
                report_error("emit_barriers: synchronization references an unbound native resource");
                return false;
            }
            if (!barrier_scratch.empty())
            {
                const auto dependency = barrier_scratch.dependency_info();
                vkCmdPipelineBarrier2(commands, &dependency);
            }
            return true;
        }

        // Flat attachment components instead of raster_pass_desc: the compiled
        // plan stores raster data as a per-pass CSR (colors span + optional
        // depth row), and the backend just consumes that directly.
        bool begin_raster_pass(command_context& commands, std::span<const raster_attachment> colors,
                               const raster_attachment* depth, render_area area, uint32_t layer_count)
        {
            if (commands == VK_NULL_HANDLE)
            {
                return false;
            }
            auto load_op = [](attachment_load_op op)
            {
                switch (op)
                {
                case attachment_load_op::load: return VK_ATTACHMENT_LOAD_OP_LOAD;
                case attachment_load_op::clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
                case attachment_load_op::dont_care: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                }
                return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            };
            auto store_op = [](attachment_store_op op)
            {
                return op == attachment_store_op::store ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            };
            auto view_desc = [](const raster_attachment& attachment, VkImageAspectFlags aspects)
            {
                return vk_image_view_desc{
                    .aspects = aspects,
                    .base_mip_level = attachment.subresource.base_mip_level,
                    .mip_level_count = attachment.subresource.mip_level_count == remaining_subresources
                                           ? VK_REMAINING_MIP_LEVELS
                                           : attachment.subresource.mip_level_count,
                    .base_array_layer = attachment.subresource.base_array_layer,
                    .array_layer_count = attachment.subresource.array_layer_count == remaining_subresources
                                             ? VK_REMAINING_ARRAY_LAYERS
                                             : attachment.subresource.array_layer_count,
                };
            };

            // --- Color attachments ---
            // H1：成员 scratch 帧间复用（clear 保留容量，稳态零分配）
            color_info_scratch.clear();
            for (const auto& attachment : colors)
            {
                VkRenderingAttachmentInfo info{
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = get_or_create_image_view(attachment.image, view_desc(attachment, VK_IMAGE_ASPECT_COLOR_BIT)),
                    .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .resolveMode = VK_RESOLVE_MODE_NONE,
                    .loadOp = load_op(attachment.load),
                    .storeOp = store_op(attachment.store),
                };
                std::copy(attachment.clear.color.begin(), attachment.clear.color.end(), info.clearValue.color.float32);
                if (attachment.resolve_image != invalid_image)
                {
                    auto resolve_desc = view_desc(attachment, VK_IMAGE_ASPECT_COLOR_BIT);
                    resolve_desc.base_mip_level = attachment.resolve_subresource.base_mip_level;
                    resolve_desc.mip_level_count = attachment.resolve_subresource.mip_level_count;
                    resolve_desc.base_array_layer = attachment.resolve_subresource.base_array_layer;
                    resolve_desc.array_layer_count = attachment.resolve_subresource.array_layer_count;
                    info.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                    info.resolveImageView = get_or_create_image_view(attachment.resolve_image, resolve_desc);
                    info.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
                if (info.imageView == VK_NULL_HANDLE ||
                    (attachment.resolve_image != invalid_image && info.resolveImageView == VK_NULL_HANDLE))
                {
                    return false;
                }
                color_info_scratch.push_back(info);
            }

            // --- Depth/stencil attachment ---
            VkRenderingAttachmentInfo depth_info{};
            const VkRenderingAttachmentInfo* depth_ref = nullptr;
            const VkRenderingAttachmentInfo* stencil = nullptr;
            if (depth != nullptr)
            {
                const auto aspects = lower_vk_aspects(depth->subresource.aspects,
                                                      static_cast<uint32_t>(image_usage::DEPTH_STENCIL_ATTACHMENT));
                depth_info = VkRenderingAttachmentInfo{
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = get_or_create_image_view(depth->image, view_desc(*depth, aspects)),
                    .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    .loadOp = load_op(depth->load),
                    .storeOp = store_op(depth->store),
                };
                depth_info.clearValue.depthStencil = {
                    depth->clear.depth,
                    depth->clear.stencil,
                };
                if (depth_info.imageView == VK_NULL_HANDLE)
                {
                    return false;
                }
                if ((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0)
                {
                    depth_ref = &depth_info;
                }
                if ((aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0)
                {
                    stencil = &depth_info;
                }
            }

            // --- Render area: fall back to the first attachment's extent when omitted ---
            if ((area.width == 0 || area.height == 0) && (!colors.empty() || depth != nullptr))
            {
                const auto logical = !colors.empty() ? colors.front().image : depth->image;
                const auto& desc = logical_image_descs[logical.index()];
                area.width = desc.extent.width;
                area.height = desc.extent.height;
            }
            const VkRenderingInfo rendering{
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = {{area.x, area.y}, {area.width, area.height}},
                .layerCount = layer_count,
                .colorAttachmentCount = static_cast<uint32_t>(color_info_scratch.size()),
                .pColorAttachments = color_info_scratch.data(),
                .pDepthAttachment = depth_ref,
                .pStencilAttachment = stencil,
            };
            vkCmdBeginRendering(commands, &rendering);
            return true;
        }

        bool end_raster_pass(command_context& commands)
        {
            if (commands == VK_NULL_HANDLE)
            {
                return false;
            }
            vkCmdEndRendering(commands);
            return true;
        }

        // =====================================================================
        // Resource binding and frame boundary
        // =====================================================================
        allocation_requirements get_image_allocation_requirements(const image_desc& desc) const noexcept
        {
            const auto native = lower_vk_image_desc(desc);
            return allocator_dispatch.image_requirements ? allocator_dispatch.image_requirements(native)
                                                         : allocation_requirements{.supports_aliasing = false};
        }

        allocation_requirements get_buffer_allocation_requirements(const buffer_desc& desc) const noexcept
        {
            const auto native = lower_vk_buffer_desc(desc);
            return allocator_dispatch.buffer_requirements ? allocator_dispatch.buffer_requirements(native)
                                                          : allocation_requirements{.supports_aliasing = false};
        }

        void bind_imported_image(image_handle logical_image, native_image_handle native_image)
        {
            if (native_image == VK_NULL_HANDLE)
            {
                report_error("bind_imported_image: native_image is VK_NULL_HANDLE (logical=" +
                             std::to_string(static_cast<unsigned>(logical_image)) + ")");
            }
            // H1：句柄稠密索引直接寻址（VK_NULL_HANDLE = 未绑定）
            if (logical_image.index() >= pending_imported_images.size())
            {
                pending_imported_images.resize(logical_image.index() + 1, VK_NULL_HANDLE);
            }
            pending_imported_images[logical_image.index()] = native_image;
            const auto physical = get_physical_image_id(logical_image);
            // native 未变时跳过 retire/覆写——与 rebind_imported_resources 的守卫对齐；
            // 否则 swapchain 等进口图会每帧销毁/重建 VkImageView 并多一次退役堆分配。
            if (physical != invalid_physical_image_id && physical.index() < images.size() &&
                images[physical.index()] != native_image)
            {
                retire_views_for_image(logical_image.index());
                images[physical.index()] = native_image;
            }
        }

        void bind_imported_buffer(buffer_handle logical_buffer, native_buffer_handle native_buffer)
        {
            bind_imported_buffer(logical_buffer, vk_native_buffer_range{native_buffer});
        }

        void bind_imported_buffer(buffer_handle logical_buffer, vk_native_buffer_range native_buffer)
        {
            if (native_buffer.buffer == VK_NULL_HANDLE)
            {
                report_error("bind_imported_buffer: native_buffer is VK_NULL_HANDLE (logical=" +
                             std::to_string(static_cast<unsigned>(logical_buffer)) + ")");
            }
            // H1：句柄稠密索引直接寻址（buffer == VK_NULL_HANDLE = 未绑定）
            if (logical_buffer.index() >= pending_imported_buffers.size())
            {
                pending_imported_buffers.resize(logical_buffer.index() + 1);
            }
            pending_imported_buffers[logical_buffer.index()] = native_buffer;
            const auto physical = get_physical_buffer_id(logical_buffer);
            if (physical != invalid_physical_buffer_id && physical.index() < buffers.size())
            {
                buffers[physical.index()] = native_buffer.buffer;
            }
        }

        void begin_frame(uint64_t frame_index, uint64_t completed_frame)
        {
            current_frame = frame_index;
            collect_retired(completed_frame);
        }

        void commit_frame() noexcept {}
        void abort_frame() noexcept {}

        // --- Image view cache: one view per (image, desc) pair ---
        [[nodiscard]] VkImageView get_or_create_image_view(image_handle logical, vk_image_view_desc desc)
        {
            const auto image = get_image(logical);
            if (image == VK_NULL_HANDLE || logical.index() >= logical_image_descs.size() || !allocator_dispatch.create_view)
            {
                report_error("get_or_create_image_view: image is unbound or allocator context is missing");
                return VK_NULL_HANDLE;
            }
            const auto& image_desc = logical_image_descs[logical.index()];
            if (desc.format == VK_FORMAT_UNDEFINED)
            {
                desc.format = lower_vk_format(image_desc.fmt);
            }
            else if (desc.format != lower_vk_format(image_desc.fmt) &&
                     (image_desc.flags & image_flags::MUTABLE_FORMAT) == image_flags::NONE)
            {
                report_error("get_or_create_image_view: format override requires VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT");
                return VK_NULL_HANDLE;
            }
            // H1：视图缓存按 image handle 直寻址——每 image 固定容量视图槽
            // （color/depth/stencil/resolve+debug 共用，上限 4，超出报错）。
            // 无扁平向量位移/段序不变量（retire 只清槽），避免 CSR 压实
            // "create-at-tail 后段序反转 → begins 失配"类缺陷。
            const std::size_t image_index = logical.index();
            if (image_index < view_cache.size())
            {
                const auto& slot = view_cache[image_index];
                for (std::uint32_t i = 0; i < slot.count; ++i)
                {
                    if (slot.views[i].desc == desc)
                    {
                        return slot.views[i].view;
                    }
                }
            }
            const VkImageViewCreateInfo create_info{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = image,
                .viewType = desc.view_type,
                .format = desc.format,
                .subresourceRange = {
                    .aspectMask = desc.aspects,
                    .baseMipLevel = desc.base_mip_level,
                    .levelCount = desc.mip_level_count,
                    .baseArrayLayer = desc.base_array_layer,
                    .layerCount = desc.array_layer_count,
                },
            };
            VkImageView view = VK_NULL_HANDLE;
            if (!allocator_dispatch.create_view(image, create_info, view))
            {
                report_error("get_or_create_image_view: vkCreateImageView failed");
                return VK_NULL_HANDLE;
            }
            if (image_index >= view_cache.size())
            {
                view_cache.resize(image_index + 1);
            }
            auto& slot = view_cache[image_index];
            if (slot.count == slot.views.size())
            {
                report_error("get_or_create_image_view: view cache slot exhausted (4 views per image)");
                allocator_dispatch.destroy_view(view);
                return VK_NULL_HANDLE;
            }
            slot.views[slot.count++] = image_view_entry{.image = image, .desc = desc, .view = view};
            return view;
        }

        // =====================================================================
        // Compile hook: (re)build physical resources
        // =====================================================================
        template <typename MetaTableT>
        void on_compile_resource_allocation(const MetaTableT& meta, const physical_resource_meta& physical_meta)
        {
            if (!allocator_dispatch.valid())
            {
                report_error("on_compile_resource_allocation: VMA allocator context is missing");
                return;
            }
            if (can_reuse_plan(meta, physical_meta))
            {
                logical_to_physical_img_id = physical_meta.handle_to_physical_img_id;
                logical_to_physical_buf_id = physical_meta.handle_to_physical_buf_id;
                logical_image_descs = meta.image_metas.descs;
                rebind_imported_resources(meta, physical_meta);
                return;
            }

            // --- Snapshot current state; survivors may be reused below ---
            auto old_images = std::move(images);
            auto old_buffers = std::move(buffers);
            auto old_owned_images = std::move(owned_images);
            auto old_owned_buffers = std::move(owned_buffers);
            auto old_image_allocations = std::move(image_allocations);
            auto old_buffer_allocations = std::move(buffer_allocations);
            auto old_image_descs = std::move(physical_image_descs);
            auto old_buffer_descs = std::move(physical_buffer_descs);
            auto old_image_names = std::move(physical_image_names);
            auto old_buffer_names = std::move(physical_buffer_names);
            auto old_physical_image_blocks = std::move(physical_image_blocks);
            auto old_physical_buffer_blocks = std::move(physical_buffer_blocks);
            auto old_image_block_keys = std::move(image_block_keys);
            auto old_buffer_block_keys = std::move(buffer_block_keys);
            auto old_image_block_requirements = std::move(image_block_requirements);
            auto old_buffer_block_requirements = std::move(buffer_block_requirements);
            auto old_views = std::move(view_cache);

            // --- Install the new plan tables ---
            logical_to_physical_img_id = physical_meta.handle_to_physical_img_id;
            logical_to_physical_buf_id = physical_meta.handle_to_physical_buf_id;
            logical_image_descs = meta.image_metas.descs;
            physical_image_descs.clear();
            physical_buffer_descs.clear();
            physical_image_names.clear();
            physical_buffer_names.clear();
            physical_image_blocks.clear();
            physical_buffer_blocks.clear();
            image_block_mapping = physical_meta.handle_to_image_memory_block;
            buffer_block_mapping = physical_meta.handle_to_buffer_memory_block;

            // --- Block keys: identical keys across recompiles mark reusable memory blocks ---
            image_block_keys = make_block_keys(meta.image_metas, image_block_mapping, physical_meta.image_memory_blocks.size());
            buffer_block_keys = make_block_keys(meta.buffer_metas, buffer_block_mapping, physical_meta.buffer_memory_blocks.size());
            image_block_requirements = physical_meta.image_memory_blocks;
            buffer_block_requirements = physical_meta.buffer_memory_blocks;

            // --- Allocate image memory blocks, stealing matching old allocations ---
            std::vector<resource_handle> matched_old_image_blocks(image_block_keys.size(), invalid_resource);
            std::vector<std::uint8_t> used_old_image_blocks(old_image_block_keys.size(), 0);
            const auto old_image_by_key = index_old_blocks<allocation_requirements>(old_image_block_keys);
            image_allocations.assign(image_block_keys.size(), nullptr);
            for (resource_handle block = 0; block < image_block_keys.size(); block++)
            {
                const auto requirement = block < image_block_requirements.size()
                                             ? image_block_requirements[block] : allocation_requirements{};
                const resource_handle old = claim_old_block(old_image_by_key, image_block_keys[block],
                                                            requirement, old_image_block_requirements,
                                                            used_old_image_blocks);
                if (old != invalid_resource)
                {
                    matched_old_image_blocks[block] = old;
                    image_allocations[block] = old_image_allocations[old];
                    old_image_allocations[old] = nullptr;
                }
                if (image_allocations[block] == nullptr &&
                    !allocator_dispatch.allocate(physical_meta.image_memory_blocks[block], image_allocations[block]))
                {
                    report_error("VMA image memory block allocation failed");
                }
            }

            // --- Allocate buffer memory blocks, stealing matching old allocations ---
            std::vector<resource_handle> matched_old_buffer_blocks(buffer_block_keys.size(), invalid_resource);
            std::vector<std::uint8_t> used_old_buffer_blocks(old_buffer_block_keys.size(), 0);
            const auto old_buffer_by_key = index_old_blocks<allocation_requirements>(old_buffer_block_keys);
            buffer_allocations.assign(buffer_block_keys.size(), nullptr);
            for (resource_handle block = 0; block < buffer_block_keys.size(); block++)
            {
                const auto requirement = block < buffer_block_requirements.size()
                                             ? buffer_block_requirements[block] : allocation_requirements{};
                const resource_handle old = claim_old_block(old_buffer_by_key, buffer_block_keys[block],
                                                            requirement, old_buffer_block_requirements,
                                                            used_old_buffer_blocks);
                if (old != invalid_resource)
                {
                    matched_old_buffer_blocks[block] = old;
                    buffer_allocations[block] = old_buffer_allocations[old];
                    old_buffer_allocations[old] = nullptr;
                }
                if (buffer_allocations[block] == nullptr &&
                    !allocator_dispatch.allocate(physical_meta.buffer_memory_blocks[block], buffer_allocations[block]))
                {
                    report_error("VMA buffer memory block allocation failed");
                }
            }

            // --- Create physical images, reusing compatible survivors from the old plan ---
            images.assign(physical_meta.physical_image_meta.size(), VK_NULL_HANDLE);
            owned_images.assign(images.size(), 0);
            for (uint32_t physical = 0; physical < physical_meta.physical_image_meta.size(); physical++)
            {
                const auto logical = physical_meta.physical_image_meta[physical];
                auto create_info = lower_vk_image_desc(meta.image_metas.descs[logical.index()]);
                physical_image_descs.push_back(create_info);
                physical_image_names.push_back(meta.image_metas.names[logical.index()]);
                const auto block = physical_meta.handle_to_image_memory_block[logical.index()];
                physical_image_blocks.push_back(block);
                if (meta.image_metas.is_imported[logical.index()])
                {
                    // H1：稠密索引直接寻址（VK_NULL_HANDLE = 未绑定）
                    if (logical.index() < pending_imported_images.size() &&
                        pending_imported_images[logical.index()] != VK_NULL_HANDLE)
                    {
                        images[physical] = pending_imported_images[logical.index()];
                    }
                    continue;
                }
                if (block == invalid_memory_block_id || block.index() >= image_allocations.size() || image_allocations[block.index()] == nullptr)
                {
                    report_error("VMA image has no valid memory block");
                    continue;
                }
                const auto old_block = matched_old_image_blocks[block.index()];
                if (old_block != invalid_resource)
                {
                    for (resource_handle old = 0; old < old_images.size(); old++)
                    {
                        if (old < old_owned_images.size() && old_owned_images[old] != 0 &&
                            old < old_physical_image_blocks.size() && old_physical_image_blocks[old].index() == old_block &&
                            old < old_image_names.size() && old_image_names[old] == meta.image_metas.names[logical.index()] &&
                            old < old_image_descs.size() && is_compatible_native_image(old_image_descs[old], create_info))
                        {
                            images[physical] = old_images[old];
                            owned_images[physical] = 1;
                            old_images[old] = VK_NULL_HANDLE;
                            old_owned_images[old] = 0;
                            break;
                        }
                    }
                }
                if (images[physical] != VK_NULL_HANDLE)
                {
                    continue;
                }
                create_info.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
                if (create_info.sType == 0)
                {
                    create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                }
                if (!allocator_dispatch.create_image(image_allocations[block.index()], create_info, images[physical]))
                {
                    report_error("vmaCreateAliasingImage2 failed");
                    continue;
                }
                owned_images[physical] = 1;
            }

            // --- Create physical buffers, reusing compatible survivors from the old plan ---
            buffers.assign(physical_meta.physical_buffer_meta.size(), VK_NULL_HANDLE);
            owned_buffers.assign(buffers.size(), 0);
            for (uint32_t physical = 0; physical < physical_meta.physical_buffer_meta.size(); physical++)
            {
                const auto logical = physical_meta.physical_buffer_meta[physical];
                auto create_info = lower_vk_buffer_desc(meta.buffer_metas.descs[logical.index()]);
                physical_buffer_descs.push_back(create_info);
                physical_buffer_names.push_back(meta.buffer_metas.names[logical.index()]);
                const auto block = physical_meta.handle_to_buffer_memory_block[logical.index()];
                physical_buffer_blocks.push_back(block);
                if (meta.buffer_metas.is_imported[logical.index()])
                {
                    // H1：稠密索引直接寻址（buffer == VK_NULL_HANDLE = 未绑定）
                    if (logical.index() < pending_imported_buffers.size() &&
                        pending_imported_buffers[logical.index()].buffer != VK_NULL_HANDLE)
                    {
                        buffers[physical] = pending_imported_buffers[logical.index()].buffer;
                    }
                    continue;
                }
                if (block == invalid_memory_block_id || block.index() >= buffer_allocations.size() || buffer_allocations[block.index()] == nullptr)
                {
                    report_error("VMA buffer has no valid memory block");
                    continue;
                }
                const auto old_block = matched_old_buffer_blocks[block.index()];
                if (old_block != invalid_resource)
                {
                    for (resource_handle old = 0; old < old_buffers.size(); old++)
                    {
                        if (old < old_owned_buffers.size() && old_owned_buffers[old] != 0 &&
                            old < old_physical_buffer_blocks.size() && old_physical_buffer_blocks[old].index() == old_block &&
                            old < old_buffer_names.size() && old_buffer_names[old] == meta.buffer_metas.names[logical.index()] &&
                            old < old_buffer_descs.size() && is_compatible_native_buffer(old_buffer_descs[old], create_info))
                        {
                            buffers[physical] = old_buffers[old];
                            owned_buffers[physical] = 1;
                            old_buffers[old] = VK_NULL_HANDLE;
                            old_owned_buffers[old] = 0;
                            break;
                        }
                    }
                }
                if (buffers[physical] != VK_NULL_HANDLE)
                {
                    continue;
                }
                if (create_info.sType == 0)
                {
                    create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                }
                if (!allocator_dispatch.create_buffer(buffer_allocations[block.index()], create_info, buffers[physical]))
                {
                    report_error("vmaCreateAliasingBuffer2 failed");
                    continue;
                }
                owned_buffers[physical] = 1;
            }

            // --- Everything not carried over is retired for deferred destruction ---
            retired_resource_batch retired{.safe_after_frame = current_frame + frames_in_flight};
            for (resource_handle old = 0; old < old_images.size(); old++)
            {
                if (old < old_owned_images.size() && old_owned_images[old] != 0 && old_images[old] != VK_NULL_HANDLE)
                {
                    retired.images.push_back(old_images[old]);
                }
            }
            for (resource_handle old = 0; old < old_buffers.size(); old++)
            {
                if (old < old_owned_buffers.size() && old_owned_buffers[old] != 0 && old_buffers[old] != VK_NULL_HANDLE)
                {
                    retired.buffers.push_back(old_buffers[old]);
                }
            }
            for (const auto allocation : old_image_allocations)
            {
                if (allocation != nullptr)
                {
                    retired.image_allocations.push_back(allocation);
                }
            }
            for (const auto allocation : old_buffer_allocations)
            {
                if (allocation != nullptr)
                {
                    retired.buffer_allocations.push_back(allocation);
                }
            }
            // --- 存活视图按新 plan 重建（编译路径，非稳态帧；
            // native image → 新物理表线性扫 → logical handle 槽归属） ---
            view_cache.clear();
            for (const auto& old_slot : old_views)
            {
                for (std::uint32_t v = 0; v < old_slot.count; ++v)
                {
                    const auto& view = old_slot.views[v];
                    const auto physical = std::find(images.begin(), images.end(), view.image);
                    if (physical == images.end() ||
                        static_cast<std::size_t>(physical - images.begin()) >= physical_meta.physical_image_meta.size())
                    {
                        retired.views.push_back(view.view);
                        continue;
                    }
                    const std::size_t logical = physical_meta.physical_image_meta[physical - images.begin()].index();
                    if (logical >= view_cache.size())
                    {
                        view_cache.resize(logical + 1);
                    }
                    auto& slot = view_cache[logical];
                    if (slot.count == slot.views.size())
                    {
                        retired.views.push_back(view.view);
                        continue;
                    }
                    slot.views[slot.count++] = view;
                }
            }
            if (!retired.images.empty() || !retired.buffers.empty() || !retired.image_allocations.empty() ||
                !retired.buffer_allocations.empty() || !retired.views.empty())
            {
                retired_resources.push_back(std::move(retired));
            }
        }

        // =====================================================================
        // Logical-to-native lookup
        // =====================================================================
        [[nodiscard]] physical_image_id get_physical_image_id(image_handle logical) const
        {
            if (logical.index() >= logical_to_physical_img_id.size())
            {
                return invalid_physical_image_id;
            }
            return logical_to_physical_img_id[logical.index()];
        }

        [[nodiscard]] physical_buffer_id get_physical_buffer_id(buffer_handle logical) const
        {
            if (logical.index() >= logical_to_physical_buf_id.size())
            {
                return invalid_physical_buffer_id;
            }
            return logical_to_physical_buf_id[logical.index()];
        }

        [[nodiscard]] native_image_handle get_image(image_handle logical) const
        {
            const auto physical = get_physical_image_id(logical);
            if (physical == invalid_physical_image_id || physical.index() >= images.size())
            {
                return VK_NULL_HANDLE;
            }
            return images[physical.index()];
        }

        [[nodiscard]] native_buffer_handle get_buffer(buffer_handle logical) const
        {
            const auto physical = get_physical_buffer_id(logical);
            if (physical == invalid_physical_buffer_id || physical.index() >= buffers.size())
            {
                return VK_NULL_HANDLE;
            }
            return buffers[physical.index()];
        }

        [[nodiscard]] vk_native_buffer_range get_buffer_range(buffer_handle logical) const
        {
            // H1：稠密索引直接寻址（barrier lowering 每 buffer op 调用，热路径）
            if (logical.index() < pending_imported_buffers.size() &&
                pending_imported_buffers[logical.index()].buffer != VK_NULL_HANDLE)
            {
                return pending_imported_buffers[logical.index()];
            }
            return vk_native_buffer_range{get_buffer(logical)};
        }

        // Physical resource creation/lifetime is still user-owned at the engine level.
        // This backend provides a minimal implementation to create transient resources
        // from render-graph allocation results (useful for samples/prototyping).

    private:
        // =====================================================================
        // Internal types
        // =====================================================================
        struct image_view_entry
        {
            VkImage image = VK_NULL_HANDLE;
            vk_image_view_desc desc{};
            VkImageView view = VK_NULL_HANDLE;
        };

        // 每 image 的固定容量视图槽（H1：handle 直寻址；无位移/段序不变量）
        struct image_view_slot
        {
            std::array<image_view_entry, 4> views{};
            std::uint32_t count = 0;
        };

        struct retired_resource_batch
        {
            // Destroyed by collect_retired() once completed_frame >= safe_after_frame.
            uint64_t safe_after_frame = 0;
            std::vector<VkImage> images;
            std::vector<VkBuffer> buffers;
            std::vector<vk_allocation_handle> image_allocations;
            std::vector<vk_allocation_handle> buffer_allocations;
            std::vector<VkImageView> views;
        };

        // =====================================================================
        // Plan reuse helpers
        // =====================================================================
        // H1：block 复用索引化——旧 key → 旧 block 候选（unordered_multimap 允许
        // 等值键），claim 时再校验 requirements 相等；消编译路径 O(n²) 双循环，
        // image/buffer 两侧共用同一实现（非稳态帧路径）。
        template <typename RequirementsT>
        [[nodiscard]] static std::unordered_multimap<uint64_t, resource_handle> index_old_blocks(
            const std::vector<uint64_t>& old_keys)
        {
            std::unordered_multimap<uint64_t, resource_handle> by_key;
            by_key.reserve(old_keys.size());
            for (resource_handle old = 0; old < old_keys.size(); old++)
            {
                by_key.emplace(old_keys[old], old);
            }
            return by_key;
        }

        template <typename RequirementsT>
        [[nodiscard]] static resource_handle claim_old_block(
            const std::unordered_multimap<uint64_t, resource_handle>& by_key,
            uint64_t key,
            const RequirementsT& requirement,
            const std::vector<RequirementsT>& old_requirements,
            std::vector<std::uint8_t>& used)
        {
            const auto [begin, end] = by_key.equal_range(key);
            for (auto it = begin; it != end; ++it)
            {
                const resource_handle old = it->second;
                if (old < used.size() && used[old] == 0 &&
                    old < old_requirements.size() && old_requirements[old] == requirement)
                {
                    used[old] = 1;
                    return old;
                }
            }
            return invalid_resource;
        }

        template <typename ResourceMetaT>
        [[nodiscard]] static std::vector<uint64_t> make_block_keys(const ResourceMetaT& meta,
                                                                   const std::vector<memory_block_id>& mapping,
                                                                   size_t block_count)
        {
            std::vector<uint64_t> keys(block_count, 0x243f6a8885a308d3ULL);
            for (resource_handle logical = 0; logical < mapping.size(); logical++)
            {
                const auto block = mapping[logical];
                if (block == invalid_memory_block_id || block.index() >= keys.size())
                {
                    continue;
                }
                keys[block.index()] = hash_combine(keys[block.index()], std::hash<std::string>{}(meta.names[logical]));
                keys[block.index()] = hash_combine(keys[block.index()], meta.desc_hashes[logical]);
                keys[block.index()] = hash_combine(keys[block.index()], static_cast<uint64_t>(meta.lifetime_classes[logical]));
            }
            return keys;
        }

        template <typename MetaTableT>
        [[nodiscard]] bool can_reuse_plan(const MetaTableT& meta, const physical_resource_meta& physical_meta) const
        {
            if (images.empty() && buffers.empty())
            {
                return false;
            }
            if (physical_image_descs.size() != physical_meta.physical_image_meta.size() ||
                physical_buffer_descs.size() != physical_meta.physical_buffer_meta.size() ||
                image_block_mapping != physical_meta.handle_to_image_memory_block ||
                buffer_block_mapping != physical_meta.handle_to_buffer_memory_block)
            {
                return false;
            }
            for (size_t physical = 0; physical < physical_image_descs.size(); physical++)
            {
                const auto logical = physical_meta.physical_image_meta[physical];
                if (!is_compatible_native_image(physical_image_descs[physical], lower_vk_image_desc(meta.image_metas.descs[logical.index()])))
                {
                    return false;
                }
            }
            for (size_t physical = 0; physical < physical_buffer_descs.size(); physical++)
            {
                const auto logical = physical_meta.physical_buffer_meta[physical];
                if (!is_compatible_native_buffer(physical_buffer_descs[physical], lower_vk_buffer_desc(meta.buffer_metas.descs[logical.index()])))
                {
                    return false;
                }
            }
            return true;
        }

        template <typename MetaTableT>
        void rebind_imported_resources(const MetaTableT& meta, const physical_resource_meta& physical_meta)
        {
            for (uint32_t physical = 0; physical < physical_meta.physical_image_meta.size(); physical++)
            {
                const auto logical = physical_meta.physical_image_meta[physical];
                if (!meta.image_metas.is_imported[logical.index()])
                {
                    continue;
                }
                // H1：稠密索引直接寻址（VK_NULL_HANDLE = 未绑定）
                if (logical.index() < pending_imported_images.size() &&
                    pending_imported_images[logical.index()] != VK_NULL_HANDLE &&
                    images[physical] != pending_imported_images[logical.index()])
                {
                    retire_views_for_image(logical.index());
                    images[physical] = pending_imported_images[logical.index()];
                }
            }
            for (uint32_t physical = 0; physical < physical_meta.physical_buffer_meta.size(); physical++)
            {
                const auto logical = physical_meta.physical_buffer_meta[physical];
                if (!meta.buffer_metas.is_imported[logical.index()])
                {
                    continue;
                }
                // H1：稠密索引直接寻址（buffer == VK_NULL_HANDLE = 未绑定）
                if (logical.index() < pending_imported_buffers.size() &&
                    pending_imported_buffers[logical.index()].buffer != VK_NULL_HANDLE)
                {
                    buffers[physical] = pending_imported_buffers[logical.index()].buffer;
                }
            }
        }

        // =====================================================================
        // Deferred destruction
        // =====================================================================
        // H1：按 logical handle 直寻址清空视图槽（调用方持有句柄）；
        // 视图延迟销毁（batch → retired_resources）。
        void retire_views_for_image(resource_handle logical_image)
        {
            retired_resource_batch batch{.safe_after_frame = current_frame + frames_in_flight};
            if (logical_image < view_cache.size())
            {
                auto& slot = view_cache[logical_image];
                for (std::uint32_t i = 0; i < slot.count; ++i)
                {
                    batch.views.push_back(slot.views[i].view);
                }
                slot.count = 0;
            }
            if (!batch.views.empty())
            {
                retired_resources.push_back(std::move(batch));
            }
        }

        void retire_current_resources()
        {
            retired_resource_batch batch{.safe_after_frame = current_frame + frames_in_flight};
            for (size_t index = 0; index < images.size(); index++)
            {
                if (index < owned_images.size() && owned_images[index] != 0 && images[index] != VK_NULL_HANDLE)
                {
                    batch.images.push_back(images[index]);
                }
            }
            for (size_t index = 0; index < buffers.size(); index++)
            {
                if (index < owned_buffers.size() && owned_buffers[index] != 0 && buffers[index] != VK_NULL_HANDLE)
                {
                    batch.buffers.push_back(buffers[index]);
                }
            }
            batch.image_allocations = std::move(image_allocations);
            batch.buffer_allocations = std::move(buffer_allocations);
            for (const auto& slot : view_cache)
            {
                for (std::uint32_t i = 0; i < slot.count; ++i)
                {
                    batch.views.push_back(slot.views[i].view);
                }
            }
            if (!batch.images.empty() || !batch.buffers.empty() || !batch.image_allocations.empty() ||
                !batch.buffer_allocations.empty() || !batch.views.empty())
            {
                retired_resources.push_back(std::move(batch));
            }
            images.clear();
            buffers.clear();
            owned_images.clear();
            owned_buffers.clear();
            image_allocations.clear();
            buffer_allocations.clear();
            view_cache.clear();
            physical_image_descs.clear();
            physical_buffer_descs.clear();
            physical_image_names.clear();
            physical_buffer_names.clear();
            physical_image_blocks.clear();
            physical_buffer_blocks.clear();
            image_block_keys.clear();
            buffer_block_keys.clear();
            image_block_requirements.clear();
            buffer_block_requirements.clear();
        }

        void collect_retired(uint64_t completed_frame)
        {
            auto iterator = retired_resources.begin();
            while (iterator != retired_resources.end())
            {
                if (iterator->safe_after_frame > completed_frame)
                {
                    ++iterator;
                    continue;
                }
                for (const auto view : iterator->views)
                {
                    allocator_dispatch.destroy_view(view);
                }
                for (const auto image : iterator->images)
                {
                    allocator_dispatch.destroy_image(image);
                }
                for (const auto buffer : iterator->buffers)
                {
                    allocator_dispatch.destroy_buffer(buffer);
                }
                for (const auto allocation : iterator->image_allocations)
                {
                    if (allocation != nullptr)
                    {
                        allocator_dispatch.free(allocation);
                    }
                }
                for (const auto allocation : iterator->buffer_allocations)
                {
                    if (allocation != nullptr)
                    {
                        allocator_dispatch.free(allocation);
                    }
                }
                iterator = retired_resources.erase(iterator);
            }
        }

        // --- Error reporting ---
        void report_error(const char* msg)
        {
            if (msg == nullptr)
            {
                return;
            }

            last_error = msg;
            if (error_callback) error_callback(msg);
        }

        void report_error(const std::string& msg) { report_error(msg.c_str()); }

        // =====================================================================
        // Member state
        // =====================================================================
        VkPhysicalDevice physical_device = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;
        vk_queue_family_indices queue_families{};
        vk_allocator_dispatch allocator_dispatch{};
        uint32_t frames_in_flight = 2;
        uint64_t current_frame = 0;

        // Optional host-owned diagnostic callback. If unset, errors remain available through last_error.
        error_callback_t error_callback;

        // Stores the last reported error message (best-effort).
        std::string last_error;

        // Mapping from logical handle -> physical id (filled at compile)
        std::vector<physical_image_id> logical_to_physical_img_id;
        std::vector<physical_buffer_id> logical_to_physical_buf_id;

        // Physical tables (one entry per physical id)
        std::vector<VkImage> images;
        std::vector<VkBuffer> buffers;

        std::vector<vk_allocation_handle> image_allocations;
        std::vector<vk_allocation_handle> buffer_allocations;
        std::vector<VkImageCreateInfo> physical_image_descs;
        std::vector<VkBufferCreateInfo> physical_buffer_descs;
        std::vector<std::string> physical_image_names;
        std::vector<std::string> physical_buffer_names;
        std::vector<memory_block_id> physical_image_blocks;
        std::vector<memory_block_id> physical_buffer_blocks;
        std::vector<image_desc> logical_image_descs;
        std::vector<memory_block_id> image_block_mapping;
        std::vector<memory_block_id> buffer_block_mapping;
        std::vector<uint64_t> image_block_keys;
        std::vector<uint64_t> buffer_block_keys;
        std::vector<allocation_requirements> image_block_requirements;
        std::vector<allocation_requirements> buffer_block_requirements;
        // 视图缓存（H1：按 image handle 直寻址的固定容量视图槽，无嵌套 vector）
        std::vector<image_view_slot> view_cache;
        std::vector<retired_resource_batch> retired_resources;

        // 录制路径 scratch（H1：帧间复用，稳态零分配）
        vk_barrier_batch barrier_scratch;                        // emit_barriers（每 pass 2 次）
        std::vector<VkRenderingAttachmentInfo> color_info_scratch; // begin_raster_pass（clear 复用）

        // Pending imported bindings（H1：句柄本是稠密索引 → 直接寻址列；
        // VK_NULL_HANDLE = 未绑定哨兵）
        std::vector<VkImage> pending_imported_images;
        std::vector<vk_native_buffer_range> pending_imported_buffers;

        // 成员位打包代理容器（H1）：vector<bool> → uint8 列（与 core P3 同口径）
        std::vector<std::uint8_t> owned_images;
        std::vector<std::uint8_t> owned_buffers;
    };
}
