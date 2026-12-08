#include "capture.hpp"
#include "cpu_timing.hpp"
#include "descriptor_tracking.hpp"
#include "crc32_hash.hpp"
#include "paths.hpp"
#include <d3dcompiler.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace reshade::api;

namespace
{
	// ------------------------------------------------------------------------------------------ always tracked
	// Shader hashes of every pipeline, and the root signature layouts (with their own copy of the ranges)

	struct pipeline_info
	{
		uint32_t vs = 0, hs = 0, ds = 0, gs = 0, ps = 0, cs = 0;
	};

	struct layout_param
	{
		pipeline_layout_param_type type = pipeline_layout_param_type::push_descriptors;
		std::vector<descriptor_range> ranges; // descriptor tables; a single entry for push descriptors
	};

	std::shared_mutex s_pipe_mutex; // (looked up by every thread that records, changed only as pipelines are made)
	std::unordered_map<uint64_t, pipeline_info> s_pipes;
	std::unordered_map<uint64_t, std::vector<layout_param>> s_layouts;
	uint32_t s_pipes_compute = 0, s_pipes_graphics = 0, s_pipes_other = 0; // created since the add-on loaded

	// ------------------------------------------------------------------------------------------ capture state

	enum class state { idle, armed, recording, collecting };

	struct list_state
	{
		std::string log;
		uint64_t gfx_pipe = 0, cs_pipe = 0;
		pipeline_layout gfx_layout = { 0 }, cs_layout = { 0 };
		std::vector<descriptor_table> gfx_tables, cs_tables;
		std::vector<std::string> gfx_push, cs_push;
		std::vector<buffer_range> gfx_cb, cs_cb; // root constant buffers, by layout parameter
		bool gfx_dirty = true, cs_dirty = true;
		bool ds_is_csm = false;                  // drawing into the sun's cascaded shadow map
		uint32_t ds_layer = 0;
		int pending_kind = 0; // 1 draw, 2 dispatch, 3 dispatch rays
		uint32_t pending_count = 0;
		char pending_last[96] = {};
	};

	HMODULE s_module = nullptr;
	bool s_enabled = false;        // FrameCapture=1 in ReShade.ini: only then the game's commands are followed for a capture
	char s_dump_shaders[256] = ""; // DumpShaders=<hex hashes> in ReShade.ini, upper case (read once)
	std::atomic<state> s_state { state::idle };
	std::chrono::steady_clock::time_point s_arm_time;
	std::mutex s_mutex;
	std::unordered_map<command_list *, list_state> s_lists;
	std::unordered_map<uint64_t, int> s_res_ids;
	std::string s_frame;
	uint32_t s_exec_index = 0;
	uint32_t s_presents = 0;
	// Constant buffer contents are written once per buffer and offset, for: each compute shader the first time, every
	// DispatchRays, the first draw into each cascade of the sun's shadow map, and whatever reads that shadow map
	std::unordered_set<std::string> s_cb_dumped;
	std::unordered_set<uint32_t> s_cs_dumped;
	uint32_t s_csm_layers_dumped = 0;
	constexpr uint64_t CB_DUMP_BYTES = 4096;
	constexpr uint32_t WARMUP_PRESENTS = 4;
	constexpr uint32_t COLLECT_PRESENTS = 8;
	char s_status[256] = "Idle.";

	bool capturing()
	{
		const state s = s_state.load(std::memory_order_relaxed);
		return s == state::recording || s == state::collecting;
	}

	void appendf(std::string &out, const char *fmt, ...)
	{
		char buf[1024];
		va_list args;
		va_start(args, fmt);
		const int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
		va_end(args);
		if (n > 0)
			out.append(buf, n < static_cast<int>(sizeof(buf)) ? n : sizeof(buf) - 1);
	}

	int res_id(resource res)
	{
		if (res.handle == 0)
			return 0;
		const auto it = s_res_ids.find(res.handle);
		if (it != s_res_ids.end())
			return it->second;
		const int id = static_cast<int>(s_res_ids.size()) + 1;
		s_res_ids.emplace(res.handle, id);
		return id;
	}

	std::string usage_str(resource_usage usage)
	{
		const uint32_t u = static_cast<uint32_t>(usage);
		std::string s;
		if (u & static_cast<uint32_t>(resource_usage::render_target)) s += "rt,";
		if (u & static_cast<uint32_t>(resource_usage::depth_stencil)) s += "ds,";
		if (u & static_cast<uint32_t>(resource_usage::shader_resource)) s += "srv,";
		if (u & static_cast<uint32_t>(resource_usage::unordered_access)) s += "uav,";
		if (u & static_cast<uint32_t>(resource_usage::constant_buffer)) s += "cb,";
		if (!s.empty())
			s.pop_back();
		return s;
	}

	// "R12 tex2 1920x1080x1 m1 f10 [rt,srv]" - type 2 = texture_1d, 3 = 2d, 4 = 3d; f = DXGI format number
	std::string res_str(device *dev, resource res)
	{
		std::string s;
		if (res.handle == 0)
			return "null";
		const resource_desc d = dev->get_resource_desc(res);
		if (d.type == resource_type::buffer)
			appendf(s, "R%d buf %llu [%s]", res_id(res), static_cast<unsigned long long>(d.buffer.size), usage_str(d.usage).c_str());
		else
			appendf(s, "R%d tex%d %ux%ux%u m%u s%u f%u [%s]", res_id(res), static_cast<int>(d.type), d.texture.width, d.texture.height,
				d.texture.depth_or_layers, d.texture.levels, d.texture.samples, static_cast<unsigned>(d.texture.format), usage_str(d.usage).c_str());
		return s;
	}

	std::string view_str(device *dev, resource_view view)
	{
		if (view.handle == 0)
			return "null";
		std::string s = res_str(dev, dev->get_resource_from_view(view));
		const resource_view_desc vd = dev->get_resource_view_desc(view);
		if (vd.type != resource_view_type::buffer && vd.type != resource_view_type::unknown)
			appendf(s, " view f%u mip%u layers %u+%u", static_cast<unsigned>(vd.format), vd.texture.first_level, vd.texture.first_layer,
				vd.texture.layers == UINT32_MAX ? 0u : vd.texture.layers);
		return s;
	}

	// The sun's cascaded shadow map: a depth texture of 4 layers, 2048 or more on a side
	bool is_csm(device *dev, resource res)
	{
		if (res.handle == 0)
			return false;
		const resource_desc d = dev->get_resource_desc(res);
		return d.type == resource_type::texture_2d && d.texture.depth_or_layers == 4 && d.texture.width >= 2048 &&
			(static_cast<uint32_t>(d.usage) & static_cast<uint32_t>(resource_usage::depth_stencil)) != 0;
	}

	// Writes a constant buffer's contents as float4 rows (only buffers in CPU-visible memory can be read)
	void dump_cb(device *dev, list_state &ls, const char *label, const buffer_range &br)
	{
		if (br.buffer.handle == 0)
			return;
		char key[64];
		std::snprintf(key, sizeof(key), "%llx:%llx", static_cast<unsigned long long>(br.buffer.handle), static_cast<unsigned long long>(br.offset));
		if (!s_cb_dumped.insert(key).second)
		{
			appendf(ls.log, "   CB %s R%d+%llu: (contents written above)\n", label, res_id(br.buffer), static_cast<unsigned long long>(br.offset));
			return;
		}
		const resource_desc d = dev->get_resource_desc(br.buffer);
		if (d.heap != memory_heap::upload && d.heap != memory_heap::readback && d.heap != memory_heap::scratch)
		{
			appendf(ls.log, "   CB %s R%d+%llu: GPU memory (heap %d), not readable\n", label, res_id(br.buffer), static_cast<unsigned long long>(br.offset), static_cast<int>(d.heap));
			return;
		}
		if (br.offset >= d.buffer.size)
			return;
		uint64_t size = br.size == UINT64_MAX ? CB_DUMP_BYTES : br.size;
		if (size > CB_DUMP_BYTES)
			size = CB_DUMP_BYTES;
		if (size > d.buffer.size - br.offset)
			size = d.buffer.size - br.offset;
		size &= ~15ull;

		void *data = nullptr;
		if (!dev->map_buffer_region(br.buffer, br.offset, size, map_access::read_only, &data) || data == nullptr)
		{
			appendf(ls.log, "   CB %s R%d+%llu: map failed\n", label, res_id(br.buffer), static_cast<unsigned long long>(br.offset));
			return;
		}
		appendf(ls.log, "   CB %s R%d+%llu (%llu bytes):\n", label, res_id(br.buffer), static_cast<unsigned long long>(br.offset), static_cast<unsigned long long>(size));
		const float *f = static_cast<const float *>(data);
		for (uint64_t row = 0; row < size / 16; ++row)
			appendf(ls.log, "    [%3llu] %.7g %.7g %.7g %.7g\n", static_cast<unsigned long long>(row), f[row * 4], f[row * 4 + 1], f[row * 4 + 2], f[row * 4 + 3]);
		dev->unmap_buffer_region(br.buffer);
	}

	void flush_pending(list_state &ls)
	{
		if (ls.pending_kind == 0)
			return;
		static const char *const names[] = { "", "draw", "dispatch", "dispatch rays" };
		appendf(ls.log, "  %s x%u (last %s)\n", names[ls.pending_kind], ls.pending_count, ls.pending_last);
		ls.pending_kind = 0;
		ls.pending_count = 0;
	}

	pipeline_info dump_pipe(list_state &ls, uint64_t handle, bool compute)
	{
		pipeline_info pi;
		bool known = false;
		{
			std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
			const auto it = s_pipes.find(handle);
			if (it != s_pipes.end())
			{
				pi = it->second;
				known = true;
			}
		}
		if (!known)
			appendf(ls.log, " PIPE unknown %llx (%s)\n", static_cast<unsigned long long>(handle), compute ? "compute" : "graphics");
		else if (compute)
			appendf(ls.log, " PIPE cs=%08X\n", pi.cs);
		else
			appendf(ls.log, " PIPE vs=%08X ps=%08X%s\n", pi.vs, pi.ps, pi.gs || pi.hs ? " (+gs/hs)" : "");
		return pi;
	}

	// The textures, buffers and constant buffers the next draw or dispatch sees; with want_cb (or when the sun's shadow
	// map is among the textures) also the contents of the constant buffers
	void dump_bindings(command_list *cmd, list_state &ls, bool compute, bool want_cb)
	{
		device *const dev = cmd->get_device();
		descriptor_tracking *const tracker = dev->get_private_data<descriptor_tracking>();
		const pipeline_layout layout = compute ? ls.cs_layout : ls.gfx_layout;
		const std::vector<descriptor_table> &tables = compute ? ls.cs_tables : ls.gfx_tables;
		const std::vector<std::string> &push = compute ? ls.cs_push : ls.gfx_push;
		const std::vector<buffer_range> &root_cbs = compute ? ls.cs_cb : ls.gfx_cb;
		std::vector<std::pair<std::string, buffer_range>> table_cbs;

		std::vector<layout_param> params;
		{
			std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
			const auto it = s_layouts.find(layout.handle);
			if (it != s_layouts.end())
				params = it->second;
		}

		for (size_t p = 0; p < push.size(); ++p)
			if (!push[p].empty())
				appendf(ls.log, "   p%zu %s\n", p, push[p].c_str());

		for (size_t p = 0; p < tables.size() && p < params.size(); ++p)
		{
			if (tables[p].handle == 0)
				continue;
			for (const descriptor_range &range : params[p].ranges)
			{
				if (range.type == descriptor_type::sampler)
					continue;
				const char reg = range.type == descriptor_type::constant_buffer ? 'b' :
					(range.type == descriptor_type::unordered_access_view || range.type == descriptor_type::buffer_unordered_access_view) ? 'u' : 't';
				if (range.count > 24)
				{
					appendf(ls.log, "   p%zu %c%u space%u x%u (large table, skipped)\n", p, reg, range.dx_register_index, range.dx_register_space, range.count);
					continue;
				}
				for (uint32_t j = 0; j < range.count; ++j)
				{
					descriptor_heap heap = { 0 };
					uint32_t offset = 0;
					dev->get_descriptor_heap_offset(tables[p], range.binding + j, 0, &heap, &offset);
					std::string what = "?";
					if (tracker != nullptr)
					{
						try
						{
							if (reg == 'b')
							{
								const buffer_range br = tracker->get_buffer_range(heap, offset);
								what = res_str(dev, br.buffer);
								appendf(what, " +%llu size %llu", static_cast<unsigned long long>(br.offset), static_cast<unsigned long long>(br.size));
								char label[32];
								std::snprintf(label, sizeof(label), "b%u", range.dx_register_index + j);
								table_cbs.emplace_back(label, br);
							}
							else
							{
								const resource_view view = tracker->get_resource_view(heap, offset);
								what = view_str(dev, view);
								if (view.handle != 0 && is_csm(dev, dev->get_resource_from_view(view)))
								{
									what += "   <-- SUN SHADOW MAP";
									want_cb = true;
								}
							}
						}
						catch (...)
						{
							what = "untracked";
						}
					}
					appendf(ls.log, "   p%zu %c%u space%u: %s\n", p, reg, range.dx_register_index + j, range.dx_register_space, what.c_str());
				}
			}
		}

		if (!want_cb)
			return;
		for (size_t p = 0; p < root_cbs.size(); ++p)
		{
			char label[32];
			std::snprintf(label, sizeof(label), "p%zu (root)", p);
			dump_cb(dev, ls, label, root_cbs[p]);
		}
		for (const auto &cb : table_cbs)
			dump_cb(dev, ls, cb.first.c_str(), cb.second);
	}

	void before_work(command_list *cmd, list_state &ls, bool compute, int kind, const char *last)
	{
		bool &dirty = compute ? ls.cs_dirty : ls.gfx_dirty;
		if (dirty || ls.pending_kind != kind)
		{
			flush_pending(ls);
			if (dirty)
			{
				const pipeline_info pi = dump_pipe(ls, compute ? ls.cs_pipe : ls.gfx_pipe, compute);
				bool want_cb = kind == 3;
				if (kind == 2 && pi.cs != 0 && s_cs_dumped.insert(pi.cs).second)
					want_cb = true;
				if (kind == 1 && ls.ds_is_csm && ls.ds_layer < 32 && (s_csm_layers_dumped & (1u << ls.ds_layer)) == 0)
				{
					s_csm_layers_dumped |= 1u << ls.ds_layer;
					appendf(ls.log, "   (first draw into sun shadow map cascade %u)\n", ls.ds_layer);
					want_cb = true;
				}
				dump_bindings(cmd, ls, compute, want_cb);
				dirty = false;
			}
		}
		ls.pending_kind = kind;
		ls.pending_count++;
		std::snprintf(ls.pending_last, sizeof(ls.pending_last), "%s", last);
	}

	// ------------------------------------------------------------------------------------------ events

	void on_init_pipeline(device *, pipeline_layout, uint32_t count, const pipeline_subobject *subobjects, pipeline pipe)
	{
		pipeline_info pi;
		for (uint32_t i = 0; i < count; ++i)
		{
			// Only the shader subobjects carry a shader_desc; the others (blend, rasterizer, ...) are other structs
			switch (subobjects[i].type)
			{
			case pipeline_subobject_type::vertex_shader:
			case pipeline_subobject_type::hull_shader:
			case pipeline_subobject_type::domain_shader:
			case pipeline_subobject_type::geometry_shader:
			case pipeline_subobject_type::pixel_shader:
			case pipeline_subobject_type::compute_shader:
				break;
			default:
				continue;
			}
			if (subobjects[i].count == 0 || subobjects[i].data == nullptr)
				continue;
			const shader_desc &sd = *static_cast<const shader_desc *>(subobjects[i].data);
			if (sd.code == nullptr || sd.code_size == 0)
				continue;
			const uint32_t hash = compute_crc32(static_cast<const uint8_t *>(sd.code), sd.code_size);
			// Developer tool (DumpShaders=<hex hashes> under [TrueVolumetricLight]): those of the game's shaders saved
			// as TrueVolumetricLight/shader_<hash>.bin, and .txt where Direct3D can disassemble them
			char hex[16];
			std::snprintf(hex, sizeof(hex), "%08X", hash);
			if (s_dump_shaders[0] != '\0' && std::strstr(s_dump_shaders, hex) != nullptr)
			{
				// Next to the add-on (the game's working folder is another)
				wchar_t name[64];
				std::swprintf(name, 64, L"TrueVolumetricLight\\shader_%08X", hash);
				const std::wstring base = module_folder(s_module) + name;
				FILE *f = nullptr;
				if (_wfopen_s(&f, (base + L".bin").c_str(), L"wb") == 0 && f != nullptr)
				{
					std::fwrite(sd.code, 1, sd.code_size, f);
					std::fclose(f);
				}
				ID3DBlob *text = nullptr;
				const HRESULT hr = D3DDisassemble(sd.code, sd.code_size, 0, nullptr, &text);
				char line[160];
				std::snprintf(line, sizeof(line), "TrueVolumetricLight: shader %08X saved (%zu bytes), disassembly %s", hash, sd.code_size,
					SUCCEEDED(hr) ? "written" : "not possible here (DXIL)");
				reshade::log::message(reshade::log::level::info, line);
				if (SUCCEEDED(hr) && text != nullptr)
				{
					f = nullptr;
					if (_wfopen_s(&f, (base + L".txt").c_str(), L"wb") == 0 && f != nullptr)
					{
						std::fwrite(text->GetBufferPointer(), 1, text->GetBufferSize(), f);
						std::fclose(f);
					}
				}
				if (text != nullptr)
					text->Release();
			}
			switch (subobjects[i].type)
			{
			case pipeline_subobject_type::vertex_shader: pi.vs = hash; break;
			case pipeline_subobject_type::hull_shader: pi.hs = hash; break;
			case pipeline_subobject_type::domain_shader: pi.ds = hash; break;
			case pipeline_subobject_type::geometry_shader: pi.gs = hash; break;
			case pipeline_subobject_type::pixel_shader: pi.ps = hash; break;
			case pipeline_subobject_type::compute_shader: pi.cs = hash; break;
			default: break;
			}
		}
		std::lock_guard<std::shared_mutex> lock(s_pipe_mutex);
		s_pipes[pipe.handle] = pi;
		if (pi.cs != 0)
			s_pipes_compute++;
		else if (pi.vs != 0 || pi.ps != 0)
			s_pipes_graphics++;
		else
			s_pipes_other++;
	}

	void on_destroy_pipeline(device *, pipeline pipe)
	{
		std::lock_guard<std::shared_mutex> lock(s_pipe_mutex);
		s_pipes.erase(pipe.handle);
	}

	void on_init_pipeline_layout(device *, uint32_t count, const pipeline_layout_param *params, pipeline_layout layout)
	{
		std::vector<layout_param> out(count);
		for (uint32_t i = 0; i < count; ++i)
		{
			out[i].type = params[i].type;
			switch (params[i].type)
			{
			case pipeline_layout_param_type::descriptor_table:
			case pipeline_layout_param_type::push_descriptors_with_ranges:
				out[i].ranges.assign(params[i].descriptor_table.ranges, params[i].descriptor_table.ranges + params[i].descriptor_table.count);
				break;
			case pipeline_layout_param_type::descriptor_table_with_flags:
			case pipeline_layout_param_type::push_descriptors_with_ranges_and_flags:
				for (uint32_t r = 0; r < params[i].descriptor_table_with_flags.count; ++r)
					out[i].ranges.push_back(params[i].descriptor_table_with_flags.ranges[r]);
				break;
			case pipeline_layout_param_type::push_descriptors:
				out[i].ranges.push_back(params[i].push_descriptors);
				break;
			default:
				break;
			}
		}
		std::lock_guard<std::shared_mutex> lock(s_pipe_mutex);
		s_layouts[layout.handle] = std::move(out);
	}

	void on_destroy_pipeline_layout(device *, pipeline_layout layout)
	{
		std::lock_guard<std::shared_mutex> lock(s_pipe_mutex);
		s_layouts.erase(layout.handle);
	}

	void on_reset_command_list(command_list *cmd)
	{
		if (!capturing())
			return;
		std::lock_guard<std::mutex> lock(s_mutex);
		s_lists[cmd] = list_state();
	}

	void on_destroy_command_list(command_list *cmd)
	{
		std::lock_guard<std::mutex> lock(s_mutex);
		s_lists.erase(cmd);
	}

	void on_bind_pipeline(command_list *cmd, pipeline_stage stages, pipeline pipe)
	{
		if (!capturing())
			return;
		// SetPipelineState arrives with all stages set, for graphics and compute alike: tell them apart by the shaders
		bool compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(pipeline_stage::compute_shader)) != 0;
		if (compute && (static_cast<uint32_t>(stages) & static_cast<uint32_t>(pipeline_stage::pixel_shader)) != 0)
		{
			std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
			const auto it = s_pipes.find(pipe.handle);
			compute = it != s_pipes.end() && it->second.cs != 0;
		}
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		if (compute)
		{
			ls.cs_pipe = pipe.handle;
			ls.cs_dirty = true;
		}
		else
		{
			ls.gfx_pipe = pipe.handle;
			ls.gfx_dirty = true;
		}
	}

	void on_bind_descriptor_tables(command_list *cmd, shader_stage stages, pipeline_layout layout, uint32_t first, uint32_t count, const descriptor_table *tables, uint32_t, const uint32_t *)
	{
		if (!capturing())
			return;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		const bool compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0;
		std::vector<descriptor_table> &dst = compute ? ls.cs_tables : ls.gfx_tables;
		pipeline_layout &dst_layout = compute ? ls.cs_layout : ls.gfx_layout;
		if (dst_layout.handle != layout.handle)
		{
			dst.clear();
			(compute ? ls.cs_push : ls.gfx_push).clear();
			(compute ? ls.cs_cb : ls.gfx_cb).clear();
			dst_layout = layout;
		}
		if (dst.size() < first + count)
			dst.resize(first + count);
		for (uint32_t i = 0; i < count; ++i)
			dst[first + i] = tables[i];
		(compute ? ls.cs_dirty : ls.gfx_dirty) = true;
	}

	void on_push_descriptors(command_list *cmd, shader_stage stages, pipeline_layout layout, uint32_t param, const descriptor_table_update &update)
	{
		if (!capturing())
			return;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		device *const dev = cmd->get_device();
		const bool compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0;
		pipeline_layout &dst_layout = compute ? ls.cs_layout : ls.gfx_layout;
		std::vector<std::string> &dst = compute ? ls.cs_push : ls.gfx_push;
		std::vector<buffer_range> &dst_cb = compute ? ls.cs_cb : ls.gfx_cb;
		if (dst_layout.handle != layout.handle)
		{
			(compute ? ls.cs_tables : ls.gfx_tables).clear();
			dst.clear();
			dst_cb.clear();
			dst_layout = layout;
		}
		if (dst.size() <= param)
			dst.resize(param + 1);
		if (dst_cb.size() <= param)
			dst_cb.resize(param + 1);
		dst_cb[param] = {};

		uint32_t reg = 0, space = 0;
		{
			std::shared_lock<std::shared_mutex> lock2(s_pipe_mutex);
			const auto it = s_layouts.find(layout.handle);
			if (it != s_layouts.end() && param < it->second.size() && !it->second[param].ranges.empty())
			{
				reg = it->second[param].ranges[0].dx_register_index;
				space = it->second[param].ranges[0].dx_register_space;
			}
		}

		std::string s;
		if (update.count > 0 && update.descriptors != nullptr)
		{
			switch (update.type)
			{
			case descriptor_type::constant_buffer:
			{
				const buffer_range &br = static_cast<const buffer_range *>(update.descriptors)[0];
				dst_cb[param] = br;
				appendf(s, "b%u space%u (root): %s +%llu size %llu", reg, space, res_str(dev, br.buffer).c_str(),
					static_cast<unsigned long long>(br.offset), static_cast<unsigned long long>(br.size));
				break;
			}
			case descriptor_type::shader_resource_view:
			case descriptor_type::buffer_shader_resource_view:
				appendf(s, "t%u space%u (root): %s", reg, space, view_str(dev, static_cast<const resource_view *>(update.descriptors)[0]).c_str());
				break;
			case descriptor_type::unordered_access_view:
			case descriptor_type::buffer_unordered_access_view:
				appendf(s, "u%u space%u (root): %s", reg, space, view_str(dev, static_cast<const resource_view *>(update.descriptors)[0]).c_str());
				break;
			default:
				break;
			}
		}
		dst[param] = s;
		(compute ? ls.cs_dirty : ls.gfx_dirty) = true;
	}

	void log_targets(command_list *cmd, uint32_t count, const resource_view *rtvs, resource_view dsv)
	{
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		device *const dev = cmd->get_device();
		flush_pending(ls);
		appendf(ls.log, "TARGETS\n");
		for (uint32_t i = 0; i < count; ++i)
			appendf(ls.log, "  RT%u %s\n", i, view_str(dev, rtvs[i]).c_str());
		ls.ds_is_csm = false;
		if (dsv.handle != 0)
		{
			appendf(ls.log, "  DS %s\n", view_str(dev, dsv).c_str());
			if (is_csm(dev, dev->get_resource_from_view(dsv)))
			{
				ls.ds_is_csm = true;
				ls.ds_layer = dev->get_resource_view_desc(dsv).texture.first_layer;
			}
		}
		ls.gfx_dirty = true;
	}

	void on_bind_render_targets(command_list *cmd, uint32_t count, const resource_view *rtvs, resource_view dsv)
	{
		if (!capturing())
			return;
		log_targets(cmd, count, rtvs, dsv);
	}

	bool on_begin_render_pass(command_list *cmd, uint32_t count, const render_pass_render_target_desc *rts, const render_pass_depth_stencil_desc *ds, render_pass_flags)
	{
		if (!capturing())
			return false;
		std::vector<resource_view> views(count);
		for (uint32_t i = 0; i < count; ++i)
			views[i] = rts[i].view;
		log_targets(cmd, count, views.data(), ds != nullptr ? ds->view : resource_view { 0 });
		return false;
	}

	bool on_draw(command_list *cmd, uint32_t vertices, uint32_t instances, uint32_t, uint32_t)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		char last[96];
		std::snprintf(last, sizeof(last), "%u verts, %u inst", vertices, instances);
		before_work(cmd, s_lists[cmd], false, 1, last);
		return false;
	}

	bool on_draw_indexed(command_list *cmd, uint32_t indices, uint32_t instances, uint32_t, int32_t, uint32_t)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		char last[96];
		std::snprintf(last, sizeof(last), "%u idx, %u inst", indices, instances);
		before_work(cmd, s_lists[cmd], false, 1, last);
		return false;
	}

	bool on_dispatch(command_list *cmd, uint32_t x, uint32_t y, uint32_t z)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		char last[96];
		std::snprintf(last, sizeof(last), "%u,%u,%u groups", x, y, z);
		before_work(cmd, s_lists[cmd], true, 2, last);
		return false;
	}

	bool on_indirect(command_list *cmd, indirect_command type, resource, uint64_t, uint32_t draw_count, uint32_t)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		const bool compute = type == indirect_command::dispatch;
		char last[96];
		std::snprintf(last, sizeof(last), "indirect type %d x%u", static_cast<int>(type), draw_count);
		before_work(cmd, s_lists[cmd], compute, compute ? 2 : 1, last);
		return false;
	}

	bool on_dispatch_rays(command_list *cmd, resource, uint64_t, uint64_t, resource, uint64_t, uint64_t, uint64_t, resource, uint64_t, uint64_t, uint64_t,
		resource, uint64_t, uint64_t, uint64_t, uint32_t width, uint32_t height, uint32_t depth)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		char last[96];
		std::snprintf(last, sizeof(last), "%ux%ux%u rays", width, height, depth);
		list_state &ls = s_lists[cmd];
		ls.cs_dirty = true; // always with its bindings and constant buffers
		before_work(cmd, ls, true, 3, last);
		return false;
	}

	bool on_build_acceleration_structure(command_list *cmd, acceleration_structure_type type, acceleration_structure_build_flags, uint32_t input_count,
		const acceleration_structure_build_input *, resource, uint64_t, resource_view, resource_view dest, acceleration_structure_build_mode mode)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		flush_pending(ls);
		appendf(ls.log, "BUILD AS %s inputs %u mode %d -> %s\n", type == acceleration_structure_type::top_level ? "TLAS" : "BLAS", input_count,
			static_cast<int>(mode), view_str(cmd->get_device(), dest).c_str());
		return false;
	}

	bool on_clear_dsv(command_list *cmd, resource_view dsv, const float *depth, const uint8_t *, uint32_t, const rect *)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		flush_pending(ls);
		appendf(ls.log, "CLEAR DS %s depth %s\n", view_str(cmd->get_device(), dsv).c_str(), depth ? std::to_string(*depth).c_str() : "-");
		return false;
	}

	bool on_clear_rtv(command_list *cmd, resource_view rtv, const float color[4], uint32_t, const rect *)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		flush_pending(ls);
		appendf(ls.log, "CLEAR RT %s (%g %g %g %g)\n", view_str(cmd->get_device(), rtv).c_str(), color[0], color[1], color[2], color[3]);
		return false;
	}

	bool on_copy_resource(command_list *cmd, resource src, resource dst)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		device *const dev = cmd->get_device();
		flush_pending(ls);
		appendf(ls.log, "COPY %s -> %s\n", res_str(dev, src).c_str(), res_str(dev, dst).c_str());
		return false;
	}

	bool on_copy_texture_region(command_list *cmd, resource src, uint32_t src_sub, const subresource_box *, resource dst, uint32_t dst_sub, const subresource_box *, filter_mode)
	{
		if (!capturing())
			return false;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		device *const dev = cmd->get_device();
		flush_pending(ls);
		appendf(ls.log, "COPY REGION %s sub%u -> %s sub%u\n", res_str(dev, src).c_str(), src_sub, res_str(dev, dst).c_str(), dst_sub);
		return false;
	}

	void on_execute_command_list(command_queue *queue, command_list *cmd)
	{
		if (!capturing())
			return;
		std::lock_guard<std::mutex> lock(s_mutex);
		list_state &ls = s_lists[cmd];
		flush_pending(ls);
		if (s_state.load() == state::collecting)
		{
			appendf(s_frame, "\n######## EXECUTE #%u  list %p  queue type %u\n", s_exec_index++, static_cast<void *>(cmd), static_cast<unsigned>(queue->get_type()));
			s_frame += ls.log;
		}
		ls.log.clear();
	}

	void write_frame()
	{
		const std::wstring file = module_folder(s_module) + L"W3VL_frame.txt";

		FILE *f = nullptr;
		if (_wfopen_s(&f, file.c_str(), L"wb") == 0 && f != nullptr)
		{
			std::fwrite(s_frame.data(), 1, s_frame.size(), f);
			std::fclose(f);
			std::snprintf(s_status, sizeof(s_status), "Captured: %u command lists, %zu KB -> W3VL_frame.txt", s_exec_index, s_frame.size() / 1024);
		}
		else
			std::snprintf(s_status, sizeof(s_status), "Could not write W3VL_frame.txt");
		reshade::log::message(reshade::log::level::info, s_status);
	}
}

void capture::register_events(HMODULE module)
{
	s_module = module;
	size_t dump_size = sizeof(s_dump_shaders);
	if (reshade::get_config_value(nullptr, "TrueVolumetricLight", "DumpShaders", s_dump_shaders, &dump_size))
		_strupr_s(s_dump_shaders, sizeof(s_dump_shaders));
	else
		s_dump_shaders[0] = '\0';
	reshade::get_config_value(nullptr, "TrueVolumetricLight", "FrameCapture", s_enabled);

	// Always: the light finds the game's shaders and descriptors through these
	descriptor_tracking::register_events();
	reshade::register_event<reshade::addon_event::init_pipeline>(TIMED(capture_part, on_init_pipeline));
	reshade::register_event<reshade::addon_event::destroy_pipeline>(TIMED(capture_part, on_destroy_pipeline));
	reshade::register_event<reshade::addon_event::init_pipeline_layout>(TIMED(capture_part, on_init_pipeline_layout));
	reshade::register_event<reshade::addon_event::destroy_pipeline_layout>(TIMED(capture_part, on_destroy_pipeline_layout));
	// Only for the developer's capture: otherwise each of the game's draws and binds called these for nothing
	if (!s_enabled)
		return;
	reshade::register_event<reshade::addon_event::reset_command_list>(TIMED(capture_part, on_reset_command_list));
	reshade::register_event<reshade::addon_event::destroy_command_list>(TIMED(capture_part, on_destroy_command_list));
	reshade::register_event<reshade::addon_event::bind_pipeline>(TIMED(capture_part, on_bind_pipeline));
	reshade::register_event<reshade::addon_event::bind_descriptor_tables>(TIMED(capture_part, on_bind_descriptor_tables));
	reshade::register_event<reshade::addon_event::push_descriptors>(TIMED(capture_part, on_push_descriptors));
	reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(TIMED(capture_part, on_bind_render_targets));
	reshade::register_event<reshade::addon_event::begin_render_pass>(TIMED(capture_part, on_begin_render_pass));
	reshade::register_event<reshade::addon_event::draw>(TIMED(capture_part, on_draw));
	reshade::register_event<reshade::addon_event::draw_indexed>(TIMED(capture_part, on_draw_indexed));
	reshade::register_event<reshade::addon_event::dispatch>(TIMED(capture_part, on_dispatch));
	reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(TIMED(capture_part, on_indirect));
	reshade::register_event<reshade::addon_event::dispatch_rays>(TIMED(capture_part, on_dispatch_rays));
	reshade::register_event<reshade::addon_event::build_acceleration_structure>(TIMED(capture_part, on_build_acceleration_structure));
	reshade::register_event<reshade::addon_event::clear_depth_stencil_view>(TIMED(capture_part, on_clear_dsv));
	reshade::register_event<reshade::addon_event::clear_render_target_view>(TIMED(capture_part, on_clear_rtv));
	reshade::register_event<reshade::addon_event::copy_resource>(TIMED(capture_part, on_copy_resource));
	reshade::register_event<reshade::addon_event::copy_texture_region>(TIMED(capture_part, on_copy_texture_region));
	reshade::register_event<reshade::addon_event::execute_command_list>(TIMED(capture_part, on_execute_command_list));
}

void capture::unregister_events()
{
	descriptor_tracking::unregister_events();
}

bool capture::enabled()
{
	return s_enabled;
}

void capture::arm(float delay_seconds)
{
	if (!s_enabled)
		return;
	s_arm_time = std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int>(delay_seconds * 1000));
	s_state = state::armed;
	std::snprintf(s_status, sizeof(s_status), "Armed: capturing in %.0f s - close the ReShade menu.", delay_seconds);
}

void capture::on_frame()
{
	switch (s_state.load())
	{
	case state::armed:
		if (std::chrono::steady_clock::now() >= s_arm_time)
		{
			std::lock_guard<std::mutex> lock(s_mutex);
			s_lists.clear();
			s_res_ids.clear();
			s_frame.clear();
			s_exec_index = 0;
			s_presents = 0;
			s_cb_dumped.clear();
			s_cs_dumped.clear();
			s_csm_layers_dumped = 0;
			{
				std::shared_lock<std::shared_mutex> lock2(s_pipe_mutex);
				appendf(s_frame, "Pipelines seen since load: %u compute, %u graphics, %u without shaders; %zu tracked now\n",
					s_pipes_compute, s_pipes_graphics, s_pipes_other, s_pipes.size());
			}
			s_state = state::recording;
			std::snprintf(s_status, sizeof(s_status), "Recording...");
		}
		break;
	// With frame generation there are several presents per rendered frame (4 with DLSS 4x), so the capture spans
	// WARMUP_PRESENTS before it collects and then COLLECT_PRESENTS presents, marked in the file
	case state::recording:
		if (++s_presents >= WARMUP_PRESENTS)
		{
			s_presents = 0;
			s_state = state::collecting;
		}
		break;
	case state::collecting:
	{
		std::lock_guard<std::mutex> lock(s_mutex);
		appendf(s_frame, "\n================================ PRESENT %u\n", s_presents);
		if (++s_presents >= COLLECT_PRESENTS)
		{
			s_state = state::idle;
			write_frame();
			s_frame.clear();
			s_frame.shrink_to_fit();
			s_lists.clear();
		}
		break;
	}
	default:
		break;
	}
}

const char *capture::status()
{
	return s_status;
}

void capture::layout_param_registers(uint64_t layout, int8_t registers[LAYOUT_PARAMS])
{
	std::fill(registers, registers + LAYOUT_PARAMS, static_cast<int8_t>(-1));
	std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
	const auto it = s_layouts.find(layout);
	if (it == s_layouts.end())
		return;
	for (size_t p = 0; p < it->second.size() && p < LAYOUT_PARAMS; ++p)
		if (const layout_param &lp = it->second[p]; !lp.ranges.empty() && lp.ranges[0].dx_register_space == 0 && lp.ranges[0].dx_register_index < 16)
			registers[p] = static_cast<int8_t>(lp.ranges[0].dx_register_index);
}

namespace
{
	// Where register reg (space 0) of a kind of descriptor sits in a root signature's descriptor tables
	template <typename Kind>
	bool find_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset, Kind is_kind)
	{
		std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
		const auto it = s_layouts.find(layout);
		if (it == s_layouts.end())
			return false;
		for (uint32_t p = 0; p < it->second.size(); ++p)
		{
			const layout_param &lp = it->second[p];
			if (lp.type != pipeline_layout_param_type::descriptor_table && lp.type != pipeline_layout_param_type::descriptor_table_with_flags)
				continue;
			for (const descriptor_range &range : lp.ranges)
			{
				if (is_kind(range.type) && range.dx_register_space == 0 && reg >= range.dx_register_index && reg < range.dx_register_index + range.count)
				{
					param = p;
					offset = range.binding + (reg - range.dx_register_index);
					return true;
				}
			}
		}
		return false;
	}
}

bool capture::find_cbv_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset)
{
	return find_in_tables(layout, reg, param, offset, [](descriptor_type t) { return t == descriptor_type::constant_buffer; });
}

bool capture::find_srv_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset)
{
	return find_in_tables(layout, reg, param, offset,
		[](descriptor_type t) { return t == descriptor_type::shader_resource_view || t == descriptor_type::buffer_shader_resource_view; });
}

bool capture::find_uav_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset)
{
	return find_in_tables(layout, reg, param, offset, [](descriptor_type t) { return t == descriptor_type::texture_unordered_access_view; });
}

uint32_t capture::pipeline_cs_hash(uint64_t pipeline)
{
	std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
	const auto it = s_pipes.find(pipeline);
	return it != s_pipes.end() ? it->second.cs : 0;
}

uint32_t capture::pipeline_ps_hash(uint64_t pipeline)
{
	std::shared_lock<std::shared_mutex> lock(s_pipe_mutex);
	const auto it = s_pipes.find(pipeline);
	return it != s_pipes.end() ? it->second.ps : 0;
}
